"""Mid-Project Audit & VRAM Stress-Testing Engine for GeneWeaver (Day 10).

Completes Phase 2 (CUDA Compilation & TUI Scaffolding) by providing:
1. `MidProjectAuditor`: Systematic CPU (`cpu_align_sequence`) vs. GPU Pooled
   (`gpu_align_with_workspace`) parity and speedup benchmarking across configurable
   chunk sizes and mismatch thresholds, evaluated against the 100x+ speedup target.
2. `run_vram_stress_test`: High-volume streaming stress test through `GPUMemoryBufferPool`
   with VRAM headroom monitoring (`pynvml` / Numba context memory info), safe chunk-size
   capping to prevent `CUDA_OUT_OF_MEMORY`, and post-cleanup memory-leak checks.
3. Structured JSON audit report export (`benchmarks/day10_mid_project_audit.json`).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

from geneweaver.baseline_cpu import cpu_align_sequence
from geneweaver.cuda_kernel import gpu_align_with_workspace
from geneweaver.gpu_info import (
    CUDAEnvironmentReport,
    compute_safe_chunk_cap_bytes,
    get_vram_status_mb,
    inspect_cuda_environment,
)
from geneweaver.memory_manager import GPUMemoryBufferPool
from geneweaver.parser import encode_sequence_numpy


@dataclass
class ComparisonBenchmarkEntry:
    """Side-by-side CPU vs. GPU alignment performance and parity record."""

    trial_name: str
    chunk_size_bytes: int
    chunk_size_mb: float
    max_mismatches: int
    cpu_hits: int
    gpu_hits: int
    parity_verified: bool
    cpu_elapsed_seconds: float
    gpu_total_seconds: float
    gpu_kernel_seconds: float
    cpu_throughput_mb_s: float
    cpu_throughput_bp_s: float
    gpu_throughput_mb_s: float
    gpu_throughput_bp_s: float
    gpu_kernel_throughput_mb_s: float
    end_to_end_speedup: float
    kernel_speedup: float
    meets_100x_target: bool


@dataclass
class VRAMStressStep:
    """Telemetry snapshot for a single chunk iteration during the VRAM stress test."""

    step_index: int
    requested_chunk_bytes: int
    capped_chunk_bytes: int
    was_capped: bool
    reallocated: bool
    workspace_allocated_mb: float
    vram_free_mb: Optional[float]
    vram_used_mb: Optional[float]
    elapsed_ms: float
    hits_found: int


@dataclass
class VRAMStressTestResult:
    """Aggregated outcome of the VRAM stress test and memory leak audit."""

    executed: bool
    execution_mode: str
    total_steps: int
    total_bases_streamed: int
    total_mb_streamed: float
    safe_chunk_cap_bytes: int
    safe_chunk_cap_mb: float
    headroom_ratio: float
    initial_free_vram_mb: Optional[float]
    min_observed_free_vram_mb: Optional[float]
    post_cleanup_free_vram_mb: Optional[float]
    peak_workspace_vram_mb: float
    reallocation_count: int
    oom_errors: int
    passed: bool
    notes: str
    steps: List[VRAMStressStep] = field(default_factory=list)


@dataclass
class MidProjectAuditReport:
    """Complete Day 10 Mid-Project Audit artifact structure."""

    audit_name: str
    generated_at: str
    guide_sequence: str
    target_speedup: float
    cuda_available: bool
    kernel_compilation_ready: bool
    is_simulator: bool
    device_name: str
    driver_version: Optional[str]
    diagnostic_message: str
    benchmark_executed: bool
    mean_end_to_end_speedup: float
    mean_kernel_speedup: float
    max_kernel_speedup: float
    all_parity_verified: bool
    speedup_target_met: bool
    overall_passed: bool
    benchmarks: List[ComparisonBenchmarkEntry]
    vram_stress_test: VRAMStressTestResult


def compute_speedup(cpu_seconds: float, gpu_seconds: float) -> float:
    """Compute speedup factor (cpu_time / gpu_time) with safe zero-division guards."""
    if cpu_seconds <= 0.0 or gpu_seconds <= 0.0:
        return 0.0
    return round(cpu_seconds / gpu_seconds, 2)


def _synthesize_uint8_genome(total_bases: int, guide_seq: str, seed: int = 42) -> np.ndarray:
    """Generate a reproducible uint8-encoded genome buffer with injected CRISPR hits."""
    rng = np.random.default_rng(seed)
    arr = rng.integers(1, 5, size=total_bases, dtype=np.uint8)
    guide_arr = encode_sequence_numpy(guide_seq, mode="numeric")
    guide_len = len(guide_arr)

    if total_bases >= guide_len * 4:
        # Inject exact and 1-2 mismatch sites at deterministic offsets
        offsets = [
            min(100, total_bases - guide_len),
            total_bases // 3,
            (2 * total_bases) // 3,
        ]
        for idx, pos in enumerate(offsets):
            if pos + guide_len <= total_bases:
                sample = guide_arr.copy()
                if idx == 1:
                    sample[0] = np.uint8((int(sample[0]) % 4) + 1)
                elif idx == 2:
                    sample[0] = np.uint8((int(sample[0]) % 4) + 1)
                    sample[5] = np.uint8((int(sample[5]) % 4) + 1)
                arr[pos : pos + guide_len] = sample
    return arr


class MidProjectAuditor:
    """Coordinates Day 10 CPU vs. GPU benchmarking, VRAM stress testing, and audit reporting."""

    def __init__(
        self,
        guide_rna: str = "GTCACCGTAGTTCATAGCGG",
        target_speedup: float = 100.0,
        threads_per_block: int = 256,
    ) -> None:
        """Initialize the Mid-Project Auditor.

        Args:
            guide_rna: 20bp CRISPR spacer sequence used for benchmarks and stress tests.
            target_speedup: Speedup factor threshold expected for native CUDA vs. CPU (default: 100.0x).
            threads_per_block: CUDA block size for kernel launches.
        """
        cleaned = guide_rna.strip().upper()
        if not cleaned:
            raise ValueError("guide_rna cannot be empty.")
        if target_speedup <= 0:
            raise ValueError(f"target_speedup must be positive, got {target_speedup}")
        if threads_per_block <= 0:
            raise ValueError(f"threads_per_block must be positive, got {threads_per_block}")

        self.guide_rna = cleaned
        self.guide_uint8 = encode_sequence_numpy(cleaned, mode="numeric")
        self.target_speedup = float(target_speedup)
        self.threads_per_block = int(threads_per_block)

    def inspect_environment(self) -> CUDAEnvironmentReport:
        """Inspect CUDA hardware, driver, and NVVM/simulator readiness."""
        return inspect_cuda_environment()

    def run_cpu_vs_gpu_benchmark(
        self,
        chunk_sizes_mb: Sequence[float] = (0.05, 0.1),
        mismatch_thresholds: Sequence[int] = (0, 2),
        genome_buffer: Optional[np.ndarray] = None,
    ) -> Tuple[List[ComparisonBenchmarkEntry], bool]:
        """Benchmark `cpu_align_sequence` against `gpu_align_with_workspace`.

        Args:
            chunk_sizes_mb: Sequence of chunk sizes in MB (1 MB = 1,048,576 bytes).
            mismatch_thresholds: Sequence of Hamming mismatch thresholds.
            genome_buffer: Optional pre-generated uint8 sequence array.

        Returns:
            Tuple of (list of ComparisonBenchmarkEntry, executed_flag).
        """
        env = self.inspect_environment()
        if not env.cuda_available or not env.kernel_compilation_ready:
            return [], False

        max_bytes = max(1, int(max(chunk_sizes_mb) * 1024 * 1024))
        if genome_buffer is not None:
            full_buf = np.ascontiguousarray(genome_buffer, dtype=np.uint8)
        else:
            full_buf = _synthesize_uint8_genome(max_bytes, self.guide_rna)

        entries: List[ComparisonBenchmarkEntry] = []
        initial_bytes = max(1024, int(min(chunk_sizes_mb) * 1024 * 1024))

        with GPUMemoryBufferPool(
            max_chunk_size=initial_bytes,
            max_guide_length=max(32, len(self.guide_uint8)),
        ) as workspace:
            # Warmup run to exclude one-time JIT overhead from benchmark trials
            warmup_slice = full_buf[: min(len(full_buf), max(len(self.guide_uint8) + 64, 512))]
            gpu_align_with_workspace(
                workspace=workspace,
                genome_chunk=warmup_slice,
                guide_rna=self.guide_uint8,
                max_mismatches=0,
                threads_per_block=self.threads_per_block,
            )

            for size_mb in chunk_sizes_mb:
                chunk_bytes = max(len(self.guide_uint8), int(size_mb * 1024 * 1024))
                sub_chunk = full_buf[:chunk_bytes]
                actual_len = int(sub_chunk.shape[0])
                actual_mb = actual_len / (1024 * 1024)

                for mm in mismatch_thresholds:
                    cpu_res = cpu_align_sequence(
                        genome_chunk=sub_chunk,
                        guide_rna=self.guide_rna,
                        max_mismatches=mm,
                    )
                    gpu_res = gpu_align_with_workspace(
                        workspace=workspace,
                        genome_chunk=sub_chunk,
                        guide_rna=self.guide_uint8,
                        max_mismatches=mm,
                        threads_per_block=self.threads_per_block,
                    )

                    cpu_loci = [(h.offset, h.hamming_distance) for h in cpu_res.hits]
                    gpu_loci = [(h.offset, h.mismatch_count) for h in gpu_res.hits]
                    parity_ok = cpu_loci == gpu_loci

                    cpu_time = cpu_res.execution_time_seconds
                    gpu_total = gpu_res.total_time_seconds
                    gpu_kernel = gpu_res.kernel_time_seconds

                    cpu_bp_s = actual_len / cpu_time if cpu_time > 0 else 0.0
                    gpu_bp_s = actual_len / gpu_total if gpu_total > 0 else 0.0
                    gpu_kern_mb_s = actual_mb / gpu_kernel if gpu_kernel > 0 else 0.0

                    e2e_speedup = compute_speedup(cpu_time, gpu_total)
                    kern_speedup = compute_speedup(cpu_time, gpu_kernel)

                    entries.append(
                        ComparisonBenchmarkEntry(
                            trial_name=f"chunk_{size_mb:.2f}MB_mm_{mm}",
                            chunk_size_bytes=actual_len,
                            chunk_size_mb=round(actual_mb, 4),
                            max_mismatches=mm,
                            cpu_hits=len(cpu_res.hits),
                            gpu_hits=len(gpu_res.hits),
                            parity_verified=parity_ok,
                            cpu_elapsed_seconds=round(cpu_time, 6),
                            gpu_total_seconds=round(gpu_total, 6),
                            gpu_kernel_seconds=round(gpu_kernel, 6),
                            cpu_throughput_mb_s=round(cpu_res.throughput_mb_s, 3),
                            cpu_throughput_bp_s=round(cpu_bp_s, 1),
                            gpu_throughput_mb_s=round(gpu_res.throughput_mb_s, 3),
                            gpu_throughput_bp_s=round(gpu_bp_s, 1),
                            gpu_kernel_throughput_mb_s=round(gpu_kern_mb_s, 3),
                            end_to_end_speedup=e2e_speedup,
                            kernel_speedup=kern_speedup,
                            meets_100x_target=kern_speedup >= self.target_speedup,
                        )
                    )

        return entries, True

    def run_vram_stress_test(
        self,
        chunk_sequence_bytes: Sequence[int] = (65_536, 131_072, 262_144, 524_288),
        headroom_ratio: float = 0.70,
        max_cap_bytes: int = 128 * 1024 * 1024,
        max_mismatches: int = 2,
    ) -> VRAMStressTestResult:
        """Stream escalating or high-volume chunks through `GPUMemoryBufferPool` safely.

        Monitors VRAM headroom via `get_vram_status_mb()`, enforces safe chunk-size caps
        using `compute_safe_chunk_cap_bytes()`, verifies zero `CUDA_OUT_OF_MEMORY` errors,
        and validates workspace memory release after `cleanup()`.

        Args:
            chunk_sequence_bytes: Ordered list of chunk sizes (in bytes) to stream.
            headroom_ratio: Max fraction of free VRAM allowed for workspace buffers.
            max_cap_bytes: Hard maximum single-chunk cap in bytes.
            max_mismatches: Hamming distance threshold during stress passes.

        Returns:
            VRAMStressTestResult summarizing stress steps, VRAM usage, and pass/fail status.
        """
        env = self.inspect_environment()
        mode_label = (
            "cudasim"
            if env.is_simulator
            else ("hardware" if env.kernel_compilation_ready else "unavailable")
        )

        _, initial_free_mb, _ = get_vram_status_mb(0)
        safe_cap_bytes = compute_safe_chunk_cap_bytes(
            free_vram_mb=initial_free_mb,
            headroom_ratio=headroom_ratio,
            min_chunk_bytes=min(1_048_576, max(1024, min(chunk_sequence_bytes))),
            max_cap_bytes=max_cap_bytes,
        )
        safe_cap_mb = round(safe_cap_bytes / (1024 * 1024), 3)

        if not env.cuda_available or not env.kernel_compilation_ready:
            return VRAMStressTestResult(
                executed=False,
                execution_mode=mode_label,
                total_steps=0,
                total_bases_streamed=0,
                total_mb_streamed=0.0,
                safe_chunk_cap_bytes=safe_cap_bytes,
                safe_chunk_cap_mb=safe_cap_mb,
                headroom_ratio=headroom_ratio,
                initial_free_vram_mb=initial_free_mb,
                min_observed_free_vram_mb=initial_free_mb,
                post_cleanup_free_vram_mb=initial_free_mb,
                peak_workspace_vram_mb=0.0,
                reallocation_count=0,
                oom_errors=0,
                passed=False,
                notes=f"Skipped VRAM stress test: {env.diagnostic_message}",
                steps=[],
            )

        steps: List[VRAMStressStep] = []
        oom_errors = 0
        total_bases = 0
        min_free_mb = initial_free_mb
        initial_alloc_size = max(1024, min(safe_cap_bytes, chunk_sequence_bytes[0]))

        # Build reusable backing buffer up to largest capped chunk
        max_capped = max(min(req, safe_cap_bytes) for req in chunk_sequence_bytes)
        backing_buf = _synthesize_uint8_genome(max_capped, self.guide_rna, seed=99)

        workspace = GPUMemoryBufferPool(
            max_chunk_size=initial_alloc_size,
            max_guide_length=max(32, len(self.guide_uint8)),
        )

        try:
            for idx, req_bytes in enumerate(chunk_sequence_bytes, start=1):
                capped_bytes = min(max(len(self.guide_uint8), req_bytes), safe_cap_bytes)
                was_capped = capped_bytes < req_bytes
                chunk_slice = backing_buf[:capped_bytes]

                prev_reallocs = workspace.reallocation_count
                t0 = time.perf_counter()
                try:
                    res = gpu_align_with_workspace(
                        workspace=workspace,
                        genome_chunk=chunk_slice,
                        guide_rna=self.guide_uint8,
                        max_mismatches=max_mismatches,
                        threads_per_block=self.threads_per_block,
                    )
                    hits_count = len(res.hits)
                except Exception as exc:
                    if "OUT_OF_MEMORY" in str(exc).upper():
                        oom_errors += 1
                    raise
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                reallocated = workspace.reallocation_count > prev_reallocs
                _, curr_free_mb, curr_used_mb = get_vram_status_mb(0)
                if curr_free_mb is not None:
                    if min_free_mb is None or curr_free_mb < min_free_mb:
                        min_free_mb = curr_free_mb

                total_bases += capped_bytes
                steps.append(
                    VRAMStressStep(
                        step_index=idx,
                        requested_chunk_bytes=req_bytes,
                        capped_chunk_bytes=capped_bytes,
                        was_capped=was_capped,
                        reallocated=reallocated,
                        workspace_allocated_mb=workspace.allocated_memory_mb,
                        vram_free_mb=curr_free_mb,
                        vram_used_mb=curr_used_mb,
                        elapsed_ms=round(elapsed_ms, 2),
                        hits_found=hits_count,
                    )
                )

            peak_ws_mb = workspace.peak_allocated_memory_mb
            reallocs = workspace.reallocation_count
        finally:
            workspace.cleanup()

        _, post_cleanup_free_mb, _ = get_vram_status_mb(0)
        leak_clean = not workspace.is_allocated and workspace.allocated_memory_mb == 0.0
        passed = (oom_errors == 0) and leak_clean and len(steps) == len(chunk_sequence_bytes)

        notes = (
            f"Streamed {len(steps)} chunks ({total_bases / (1024 * 1024):.2f} MB) with "
            f"{reallocs} dynamic workspace expansions, 0 OOM errors, and clean buffer release."
            if passed
            else "VRAM stress test encountered errors or incomplete cleanup."
        )

        return VRAMStressTestResult(
            executed=True,
            execution_mode=mode_label,
            total_steps=len(steps),
            total_bases_streamed=total_bases,
            total_mb_streamed=round(total_bases / (1024 * 1024), 3),
            safe_chunk_cap_bytes=safe_cap_bytes,
            safe_chunk_cap_mb=safe_cap_mb,
            headroom_ratio=headroom_ratio,
            initial_free_vram_mb=initial_free_mb,
            min_observed_free_vram_mb=min_free_mb,
            post_cleanup_free_vram_mb=post_cleanup_free_mb,
            peak_workspace_vram_mb=peak_ws_mb,
            reallocation_count=reallocs,
            oom_errors=oom_errors,
            passed=passed,
            notes=notes,
            steps=steps,
        )

    def run_full_audit(
        self,
        chunk_sizes_mb: Sequence[float] = (0.05, 0.1),
        mismatch_thresholds: Sequence[int] = (0, 2),
        stress_chunks_bytes: Sequence[int] = (65_536, 131_072, 262_144, 524_288),
        headroom_ratio: float = 0.70,
    ) -> MidProjectAuditReport:
        """Execute full Day 10 CPU vs. GPU benchmark and VRAM stress test."""
        env = self.inspect_environment()
        device_name = env.devices[0].name if env.devices else "None (CPU Only)"

        benchmarks, bench_executed = self.run_cpu_vs_gpu_benchmark(
            chunk_sizes_mb=chunk_sizes_mb,
            mismatch_thresholds=mismatch_thresholds,
        )
        stress_res = self.run_vram_stress_test(
            chunk_sequence_bytes=stress_chunks_bytes,
            headroom_ratio=headroom_ratio,
        )

        if benchmarks:
            mean_e2e = round(
                sum(b.end_to_end_speedup for b in benchmarks) / len(benchmarks), 2
            )
            mean_kern = round(
                sum(b.kernel_speedup for b in benchmarks) / len(benchmarks), 2
            )
            max_kern = max(b.kernel_speedup for b in benchmarks)
            all_parity = all(b.parity_verified for b in benchmarks)
            target_met = max_kern >= self.target_speedup
        else:
            mean_e2e = 0.0
            mean_kern = 0.0
            max_kern = 0.0
            all_parity = False
            target_met = False

        # In simulator mode, parity and zero-OOM VRAM stress determine pass;
        # on hardware CUDA, also highlight whether 100x speedup target was hit.
        if env.is_simulator:
            overall_passed = bench_executed and all_parity and stress_res.passed
        else:
            overall_passed = bench_executed and all_parity and stress_res.passed and target_met

        return MidProjectAuditReport(
            audit_name="GeneWeaver_Day10_Mid_Project_Audit",
            generated_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            guide_sequence=self.guide_rna,
            target_speedup=self.target_speedup,
            cuda_available=env.cuda_available,
            kernel_compilation_ready=env.kernel_compilation_ready,
            is_simulator=env.is_simulator,
            device_name=device_name,
            driver_version=env.driver_version,
            diagnostic_message=env.diagnostic_message,
            benchmark_executed=bench_executed,
            mean_end_to_end_speedup=mean_e2e,
            mean_kernel_speedup=mean_kern,
            max_kernel_speedup=max_kern,
            all_parity_verified=all_parity,
            speedup_target_met=target_met,
            overall_passed=overall_passed,
            benchmarks=benchmarks,
            vram_stress_test=stress_res,
        )

    @staticmethod
    def export_report(
        report: MidProjectAuditReport,
        output_path: Union[str, Path] = "benchmarks/day10_mid_project_audit.json",
    ) -> Path:
        """Persist the structured Mid-Project Audit Report to JSON."""
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "w", encoding="utf-8") as fh:
            json.dump(asdict(report), fh, indent=2)
        return dest
