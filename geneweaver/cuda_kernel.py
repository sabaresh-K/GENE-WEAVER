"""Numba CUDA sequence alignment kernel and host dispatch wrapper for GeneWeaver.

Provides:
- `@cuda.jit` sliding-window alignment kernel comparing uint8-encoded genomic sequences
  with early mismatch-threshold exit to conserve GPU warp cycles.
- Host orchestration function `gpu_align_sequence()` handling H2D/D2H memory transfers,
  launch grid computation via `recommend_grid_config()`, synchronization, and match extraction.
- Memory-pooled orchestration `gpu_align_with_workspace()` utilizing `GPUMemoryBufferPool`
  to eliminate repeated `cudaMalloc`/`cudaFree` allocations during multi-chunk streaming.
- Full parity with `CPUAligner` and `cpu_align_sequence`, compatible with both physical
  NVIDIA GPUs and Numba's CUDA simulator (`NUMBA_ENABLE_CUDASIM=1`).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union
import numpy as np
from numba import cuda

from geneweaver.gpu_info import recommend_grid_config
from geneweaver.memory_manager import GPUMemoryBufferPool, TransferTimingBreakdown
from geneweaver.parser import decode_sequence_numpy, encode_sequence_numpy

# Sentinel value indicating that a sliding window exceeded the mismatch threshold
MISMATCH_SENTINEL = np.uint8(255)
MAX_SUPPORTED_MISMATCHES = 254


@cuda.jit
def crispr_align_kernel(
    genome_chunk: np.ndarray,
    guide_rna: np.ndarray,
    max_mismatches: int,
    mismatch_out: np.ndarray,
) -> None:
    """CUDA kernel executing 1D sliding-window alignment for a CRISPR guide RNA.

    Each thread evaluates exactly one genomic window offset:
        - pos = cuda.grid(1)
        - Computes Hamming distance against guide_rna.
        - Exits early if mismatch count exceeds max_mismatches.
        - Stores mismatch count (or 255 if exceeded) in mismatch_out[pos].

    Args:
        genome_chunk: 1D uint8 array of reference genome sequence (A=1, C=2, G=3, T=4, N=0).
        guide_rna: 1D uint8 array of query guide sequence.
        max_mismatches: Maximum Hamming distance threshold (<= 254).
        mismatch_out: 1D uint8 array of size (len(genome_chunk) - len(guide_rna) + 1).
    """
    pos = cuda.grid(1)
    chunk_len = genome_chunk.shape[0]
    guide_len = guide_rna.shape[0]

    # Strict bounds checking: ensure window fits entirely within chunk
    if pos <= chunk_len - guide_len:
        mismatches = 0
        for j in range(guide_len):
            if genome_chunk[pos + j] != guide_rna[j]:
                mismatches += 1
                if mismatches > max_mismatches:
                    break

        if mismatches <= max_mismatches:
            mismatch_out[pos] = mismatches
        else:
            mismatch_out[pos] = 255


@dataclass
class GPUAlignmentHit:
    """Represents a matched target identified by the GPU kernel."""

    offset: int
    mismatch_count: int
    aligned_seq: str
    has_pam_ngg: bool = False
    pam_sequence: Optional[str] = None


@dataclass
class GPUAlignmentResult:
    """Execution performance metrics and matched loci from GPU alignment."""

    hits: List[GPUAlignmentHit]
    kernel_time_seconds: float
    total_time_seconds: float
    transfer_h2d_seconds: float
    transfer_d2h_seconds: float
    total_bases_scanned: int
    throughput_mb_s: float
    throughput_mbp_s: float
    blocks_launched: int
    threads_per_block: int
    timing_breakdown: Optional[TransferTimingBreakdown] = None


def _normalize_uint8_sequence(seq: Union[np.ndarray, str, bytes, bytearray], name: str) -> np.ndarray:
    """Normalize input sequence to a 1D C-contiguous uint8 numeric-encoded NumPy array."""
    if isinstance(seq, np.ndarray):
        arr = np.ascontiguousarray(seq, dtype=np.uint8)
    else:
        arr = np.ascontiguousarray(encode_sequence_numpy(seq, mode="numeric"), dtype=np.uint8)

    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D sequence array, got shape {arr.shape}.")
    return arr


def _validate_alignment_params(
    guide_len: int,
    max_mismatches: int,
    threads_per_block: int,
) -> None:
    """Validate alignment arguments shared across standalone and pooled execution paths."""
    if max_mismatches < 0 or max_mismatches > MAX_SUPPORTED_MISMATCHES:
        raise ValueError(
            f"max_mismatches must be non-negative and <= {MAX_SUPPORTED_MISMATCHES}, got {max_mismatches}"
        )
    if threads_per_block <= 0:
        raise ValueError(f"threads_per_block must be positive, got {threads_per_block}")
    if guide_len == 0:
        raise ValueError("guide_rna cannot be empty.")


def _extract_alignment_hits(
    chunk_uint8: np.ndarray,
    h_mismatch_out: np.ndarray,
    guide_len: int,
    max_mismatches: int,
    check_pam: bool = True,
) -> List[GPUAlignmentHit]:
    """Decode matching window coordinates and optional SpCas9 NGG PAM proximity."""
    chunk_len = int(chunk_uint8.shape[0])
    hits: List[GPUAlignmentHit] = []
    matching_indices = np.where(h_mismatch_out <= max_mismatches)[0]
    g_code = np.uint8(3)

    for offset in matching_indices:
        offset_int = int(offset)
        mm = int(h_mismatch_out[offset_int])
        window_slice = chunk_uint8[offset_int : offset_int + guide_len]
        aligned_str = decode_sequence_numpy(window_slice, mode="numeric")

        has_pam = False
        pam_str: Optional[str] = None
        if check_pam and guide_len == 20 and offset_int + 23 <= chunk_len:
            pam_slice = chunk_uint8[offset_int + 20 : offset_int + 23]
            if pam_slice[1] == g_code and pam_slice[2] == g_code:
                has_pam = True
            pam_str = decode_sequence_numpy(pam_slice, mode="numeric")

        hits.append(
            GPUAlignmentHit(
                offset=offset_int,
                mismatch_count=mm,
                aligned_seq=aligned_str,
                has_pam_ngg=has_pam,
                pam_sequence=pam_str,
            )
        )
    return hits


def _build_alignment_result(
    hits: List[GPUAlignmentHit],
    chunk_len: int,
    transfer_h2d_time: float,
    kernel_time: float,
    transfer_d2h_time: float,
    total_time: float,
    blocks: int,
    threads: int,
    allocated_memory_mb: float,
) -> GPUAlignmentResult:
    """Assemble standardized GPUAlignmentResult and TransferTimingBreakdown metrics."""
    size_mb = chunk_len / (1024 * 1024)
    size_mbp = chunk_len / 1_000_000.0
    throughput_mb_s = size_mb / total_time if total_time > 0 else 0.0
    throughput_mbp_s = size_mbp / total_time if total_time > 0 else 0.0

    timing_breakdown = TransferTimingBreakdown(
        h2d_time_ms=round(transfer_h2d_time * 1000, 3),
        kernel_time_ms=round(kernel_time * 1000, 3),
        d2h_time_ms=round(transfer_d2h_time * 1000, 3),
        total_time_ms=round(total_time * 1000, 3),
        chunk_size_bytes=chunk_len,
        chunk_size_mb=round(size_mb, 3),
        effective_throughput_mb_s=round(throughput_mb_s, 2),
        kernel_throughput_mb_s=round(size_mb / kernel_time if kernel_time > 0 else 0.0, 2),
        allocated_device_memory_mb=allocated_memory_mb,
    )

    return GPUAlignmentResult(
        hits=hits,
        kernel_time_seconds=kernel_time,
        total_time_seconds=total_time,
        transfer_h2d_seconds=transfer_h2d_time,
        transfer_d2h_seconds=transfer_d2h_time,
        total_bases_scanned=chunk_len,
        throughput_mb_s=throughput_mb_s,
        throughput_mbp_s=throughput_mbp_s,
        blocks_launched=blocks,
        threads_per_block=threads,
        timing_breakdown=timing_breakdown,
    )


def _short_chunk_result(chunk_len: int, threads_per_block: int) -> GPUAlignmentResult:
    """Return empty alignment result when chunk is shorter than the guide RNA."""
    return GPUAlignmentResult(
        hits=[],
        kernel_time_seconds=0.0,
        total_time_seconds=0.0,
        transfer_h2d_seconds=0.0,
        transfer_d2h_seconds=0.0,
        total_bases_scanned=chunk_len,
        throughput_mb_s=0.0,
        throughput_mbp_s=0.0,
        blocks_launched=0,
        threads_per_block=threads_per_block,
        timing_breakdown=TransferTimingBreakdown(
            h2d_time_ms=0.0,
            kernel_time_ms=0.0,
            d2h_time_ms=0.0,
            total_time_ms=0.0,
            chunk_size_bytes=chunk_len,
            chunk_size_mb=round(chunk_len / (1024 * 1024), 4),
            effective_throughput_mb_s=0.0,
            kernel_throughput_mb_s=0.0,
            allocated_device_memory_mb=0.0,
        ),
    )


def gpu_align_sequence(
    genome_chunk: Union[np.ndarray, str, bytes, bytearray],
    guide_rna: Union[np.ndarray, str, bytes, bytearray],
    max_mismatches: int = 3,
    threads_per_block: int = 256,
    check_pam: bool = True,
) -> GPUAlignmentResult:
    """Host dispatch function executing CUDA-accelerated CRISPR sequence alignment with standard allocation.

    Args:
        genome_chunk: Genomic sequence (uint8 np.ndarray or raw string/bytes).
        guide_rna: Query guide RNA (uint8 np.ndarray or string).
        max_mismatches: Maximum allowable Hamming distance (default 3, <= 254).
        threads_per_block: Threads per CUDA block (default 256).
        check_pam: Whether to evaluate downstream SpCas9 NGG PAM motif for 20bp guides.

    Returns:
        GPUAlignmentResult containing hit records and granular timing/throughput metrics.

    Raises:
        ValueError: If guide_rna is empty or parameters are out of range.
    """
    chunk_uint8 = _normalize_uint8_sequence(genome_chunk, "genome_chunk")
    guide_uint8 = _normalize_uint8_sequence(guide_rna, "guide_rna")

    chunk_len = int(chunk_uint8.shape[0])
    guide_len = int(guide_uint8.shape[0])
    _validate_alignment_params(guide_len, max_mismatches, threads_per_block)

    total_start = time.perf_counter()

    if chunk_len < guide_len:
        return _short_chunk_result(chunk_len, threads_per_block)

    num_windows = chunk_len - guide_len + 1
    grid_cfg = recommend_grid_config(
        sequence_length=chunk_len,
        threads_per_block=threads_per_block,
        guide_length=guide_len,
    )
    blocks, threads = grid_cfg.blocks_per_grid, grid_cfg.threads_per_block

    # Host-to-Device transfers (recurrent allocation)
    t_h2d_start = time.perf_counter()
    d_genome = cuda.to_device(chunk_uint8)
    d_guide = cuda.to_device(guide_uint8)
    d_mismatch_out = cuda.device_array(num_windows, dtype=np.uint8)
    transfer_h2d_time = time.perf_counter() - t_h2d_start

    # Kernel execution
    t_kernel_start = time.perf_counter()
    crispr_align_kernel[blocks, threads](
        d_genome,
        d_guide,
        max_mismatches,
        d_mismatch_out,
    )
    cuda.synchronize()
    kernel_time = time.perf_counter() - t_kernel_start

    # Device-to-Host transfer
    t_d2h_start = time.perf_counter()
    h_mismatch_out = d_mismatch_out.copy_to_host()
    transfer_d2h_time = time.perf_counter() - t_d2h_start

    hits = _extract_alignment_hits(
        chunk_uint8=chunk_uint8,
        h_mismatch_out=h_mismatch_out,
        guide_len=guide_len,
        max_mismatches=max_mismatches,
        check_pam=check_pam,
    )
    total_time = time.perf_counter() - total_start
    alloc_mb = round((chunk_len + guide_len + num_windows) / (1024 * 1024), 3)

    return _build_alignment_result(
        hits=hits,
        chunk_len=chunk_len,
        transfer_h2d_time=transfer_h2d_time,
        kernel_time=kernel_time,
        transfer_d2h_time=transfer_d2h_time,
        total_time=total_time,
        blocks=blocks,
        threads=threads,
        allocated_memory_mb=alloc_mb,
    )


def gpu_align_with_workspace(
    workspace: GPUMemoryBufferPool,
    genome_chunk: Union[np.ndarray, str, bytes, bytearray],
    guide_rna: Union[np.ndarray, str, bytes, bytearray],
    max_mismatches: int = 3,
    threads_per_block: int = 256,
    check_pam: bool = True,
) -> GPUAlignmentResult:
    """Execute sequence alignment reusing pre-allocated device buffers in `workspace`.

    Eliminates recurrent `cudaMalloc` and `cudaFree` driver calls across streamed chunks.
    Automatically grows workspace buffer capacity if a chunk exceeds current dimensions.

    Args:
        workspace: Initialized `GPUMemoryBufferPool` instance.
        genome_chunk: Genomic sequence (uint8 np.ndarray or raw string/bytes).
        guide_rna: Query guide RNA (uint8 np.ndarray or string).
        max_mismatches: Maximum allowable Hamming distance (default 3, <= 254).
        threads_per_block: Threads per CUDA block (default 256).
        check_pam: Whether to evaluate downstream SpCas9 NGG PAM motif for 20bp guides.

    Returns:
        GPUAlignmentResult containing hit records and detailed transfer vs compute breakdown.
    """
    chunk_uint8 = _normalize_uint8_sequence(genome_chunk, "genome_chunk")
    guide_uint8 = _normalize_uint8_sequence(guide_rna, "guide_rna")

    chunk_len = int(chunk_uint8.shape[0])
    guide_len = int(guide_uint8.shape[0])
    _validate_alignment_params(guide_len, max_mismatches, threads_per_block)

    total_start = time.perf_counter()

    if chunk_len < guide_len:
        return _short_chunk_result(chunk_len, threads_per_block)

    num_windows = chunk_len - guide_len + 1

    # Ensure persistent device buffer capacity (resizes safely if chunk exceeds capacity)
    workspace.ensure_capacity(chunk_len=chunk_len, guide_len=guide_len)

    grid_cfg = recommend_grid_config(
        sequence_length=chunk_len,
        threads_per_block=threads_per_block,
        guide_length=guide_len,
    )
    blocks, threads = grid_cfg.blocks_per_grid, grid_cfg.threads_per_block

    # Host-to-Device transfer into pre-allocated slices
    t_h2d_start = time.perf_counter()
    d_chunk_slice = workspace.d_genome[:chunk_len]
    d_guide_slice = workspace.d_guide[:guide_len]
    d_out_slice = workspace.d_mismatch_out[:num_windows]

    if workspace.pinned_genome is not None:
        h_chunk_view = workspace.pinned_genome[:chunk_len]
        np.copyto(h_chunk_view, chunk_uint8)
        d_chunk_slice.copy_to_device(h_chunk_view)
    else:
        d_chunk_slice.copy_to_device(chunk_uint8)

    d_guide_slice.copy_to_device(guide_uint8)
    transfer_h2d_time = time.perf_counter() - t_h2d_start

    # Kernel execution
    t_kernel_start = time.perf_counter()
    crispr_align_kernel[blocks, threads](
        d_chunk_slice,
        d_guide_slice,
        max_mismatches,
        d_out_slice,
    )
    cuda.synchronize()
    kernel_time = time.perf_counter() - t_kernel_start

    # Device-to-Host transfer reusing pre-allocated host buffer
    t_d2h_start = time.perf_counter()
    if workspace.pinned_out is not None:
        h_mismatch_out = workspace.pinned_out[:num_windows]
        d_out_slice.copy_to_host(ary=h_mismatch_out)
    else:
        h_mismatch_out = d_out_slice.copy_to_host()
    transfer_d2h_time = time.perf_counter() - t_d2h_start

    hits = _extract_alignment_hits(
        chunk_uint8=chunk_uint8,
        h_mismatch_out=h_mismatch_out,
        guide_len=guide_len,
        max_mismatches=max_mismatches,
        check_pam=check_pam,
    )
    total_time = time.perf_counter() - total_start

    return _build_alignment_result(
        hits=hits,
        chunk_len=chunk_len,
        transfer_h2d_time=transfer_h2d_time,
        kernel_time=kernel_time,
        transfer_d2h_time=transfer_d2h_time,
        total_time=total_time,
        blocks=blocks,
        threads=threads,
        allocated_memory_mb=workspace.allocated_memory_mb,
    )
