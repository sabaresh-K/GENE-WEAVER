"""GPU memory buffer manager and pre-allocated device workspace for GeneWeaver.

Provides:
- `GPUMemoryBufferPool`: Pre-allocates and manages persistent device arrays
  and page-locked (pinned) host memory to eliminate recurrent `cudaMalloc`
  and `cudaFree` runtime latency during multi-chunk genomic streaming.
- Context manager support (`with GPUMemoryBufferPool(...) as pool:`) for
  guaranteed leak-free cleanup.
- Granular breakdown of PCIe data transfer timings: Host-to-Device (H2D),
  pure GPU kernel compute, Device-to-Host (D2H), and total wall-clock latency.
- Dynamic capacity growth that releases old device buffers before allocating
  larger ones to minimize peak VRAM spikes.
"""

from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Any, Optional
import numpy as np
from numba import cuda


@dataclass
class TransferTimingBreakdown:
    """Detailed latency profiling for PCIe data movement and kernel compute."""

    h2d_time_ms: float
    kernel_time_ms: float
    d2h_time_ms: float
    total_time_ms: float
    chunk_size_bytes: int
    chunk_size_mb: float
    effective_throughput_mb_s: float
    kernel_throughput_mb_s: float
    allocated_device_memory_mb: float


class GPUMemoryBufferPool:
    """Pre-allocated device workspace for zero-reallocation GPU sequence alignment."""

    def __init__(
        self,
        max_chunk_size: int = 1_048_576,  # 1 MB default
        max_guide_length: int = 32,
        use_pinned_host_memory: bool = True,
    ) -> None:
        """Initialize and allocate persistent device buffers.

        Args:
            max_chunk_size: Initial buffer capacity in bases (bytes) for genomic chunks.
            max_guide_length: Maximum anticipated guide RNA query length in bases (bytes).
            use_pinned_host_memory: If True, uses page-locked host memory (`cuda.pinned_array`)
                                    for faster asynchronous PCIe transfers if supported.
        """
        if max_chunk_size <= 0:
            raise ValueError(f"max_chunk_size must be positive, got {max_chunk_size}")
        if max_guide_length <= 0:
            raise ValueError(f"max_guide_length must be positive, got {max_guide_length}")

        self.max_chunk_size = max_chunk_size
        self.max_guide_length = max_guide_length
        self.use_pinned = use_pinned_host_memory

        self._allocated_bytes = 0
        self._peak_allocated_bytes = 0
        self.reallocation_count = 0
        self.d_genome: Optional[Any] = None
        self.d_guide: Optional[Any] = None
        self.d_mismatch_out: Optional[Any] = None
        self.pinned_genome: Optional[np.ndarray] = None
        self.pinned_out: Optional[np.ndarray] = None

        self._allocate_buffers()

    def __enter__(self) -> GPUMemoryBufferPool:
        """Enter runtime context, ensuring buffers are allocated."""
        if not self.is_allocated:
            self._allocate_buffers()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Exit runtime context and release all device/pinned buffers."""
        self.cleanup()

    @property
    def is_allocated(self) -> bool:
        """Return True if persistent device buffers are currently allocated."""
        return (
            self.d_genome is not None
            and self.d_guide is not None
            and self.d_mismatch_out is not None
        )

    def _release_references(self) -> None:
        """Release internal array references prior to reallocation or shutdown."""
        self.d_genome = None
        self.d_guide = None
        self.d_mismatch_out = None
        self.pinned_genome = None
        self.pinned_out = None
        self._allocated_bytes = 0

    def _allocate_buffers(self) -> None:
        """Allocate or resize persistent device arrays."""
        # Allocate output buffer for full chunk_size so shorter guide RNAs (down to 1bp)
        # never exceed d_mismatch_out capacity (num_windows <= max_chunk_size).
        num_windows = max(1, self.max_chunk_size)

        # 1. Device memory pre-allocation
        self.d_genome = cuda.device_array(self.max_chunk_size, dtype=np.uint8)
        self.d_guide = cuda.device_array(self.max_guide_length, dtype=np.uint8)
        self.d_mismatch_out = cuda.device_array(num_windows, dtype=np.uint8)

        # 2. Pinned host memory (page-locked)
        if self.use_pinned:
            try:
                self.pinned_genome = cuda.pinned_array(self.max_chunk_size, dtype=np.uint8)
                self.pinned_out = cuda.pinned_array(num_windows, dtype=np.uint8)
            except Exception:
                # Graceful fallback to standard NumPy arrays under simulator or non-supported drivers
                self.pinned_genome = np.zeros(self.max_chunk_size, dtype=np.uint8)
                self.pinned_out = np.zeros(num_windows, dtype=np.uint8)
        else:
            self.pinned_genome = np.zeros(self.max_chunk_size, dtype=np.uint8)
            self.pinned_out = np.zeros(num_windows, dtype=np.uint8)

        # Total device buffer footprint in bytes: chunk + guide + mismatch output
        self._allocated_bytes = self.max_chunk_size + self.max_guide_length + num_windows
        if self._allocated_bytes > self._peak_allocated_bytes:
            self._peak_allocated_bytes = self._allocated_bytes

    def ensure_capacity(self, chunk_len: int, guide_len: int = 20) -> bool:
        """Check and expand buffer capacities dynamically if an input exceeds capacity.

        Releases old device allocations before allocating larger buffers so peak VRAM
        does not temporarily spike.

        Args:
            chunk_len: Required chunk capacity in bytes.
            guide_len: Required guide capacity in bytes.

        Returns:
            True if allocation/reallocation occurred, False if existing buffers were reused.
        """
        if chunk_len <= 0 or guide_len <= 0:
            raise ValueError("chunk_len and guide_len must be positive integers.")

        needs_alloc = not self.is_allocated
        new_chunk_cap = self.max_chunk_size
        new_guide_cap = self.max_guide_length

        if chunk_len > self.max_chunk_size:
            # Expand by 1.5x with minimum headroom
            new_chunk_cap = max(chunk_len, int(self.max_chunk_size * 1.5))
            needs_alloc = True

        if guide_len > self.max_guide_length:
            new_guide_cap = max(guide_len, int(self.max_guide_length * 2))
            needs_alloc = True

        if needs_alloc:
            was_allocated = self.is_allocated
            # Free old device arrays prior to allocating larger ones to avoid OOM spikes
            self._release_references()
            gc.collect()
            self.max_chunk_size = new_chunk_cap
            self.max_guide_length = new_guide_cap
            self._allocate_buffers()
            if was_allocated:
                self.reallocation_count += 1

        return needs_alloc

    @property
    def allocated_memory_mb(self) -> float:
        """Total currently pre-allocated device memory footprint in Megabytes."""
        return round(self._allocated_bytes / (1024 * 1024), 3)

    @property
    def peak_allocated_memory_mb(self) -> float:
        """Peak device memory footprint observed over workspace lifetime in Megabytes."""
        return round(self._peak_allocated_bytes / (1024 * 1024), 3)

    def reset(self) -> None:
        """Reset host and device mismatch buffers to sentinel values without freeing VRAM."""
        if self.pinned_out is not None:
            self.pinned_out.fill(255)
            if self.d_mismatch_out is not None:
                self.d_mismatch_out.copy_to_device(self.pinned_out)

    def cleanup(self) -> None:
        """Explicitly release references to GPU and pinned host buffers."""
        self._release_references()
        gc.collect()
