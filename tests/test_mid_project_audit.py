"""Unit and integration tests for Day 10 Mid-Project Audit, VRAM stress tests, and Day 6-9 fixes."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pytest

from geneweaver.baseline_cpu import cpu_align_sequence
from geneweaver.cuda_kernel import gpu_align_sequence, gpu_align_with_workspace
from geneweaver.gpu_info import (
    CUDAEnvironmentReport,
    compute_safe_chunk_cap_bytes,
)
from geneweaver.memory_manager import GPUMemoryBufferPool
from geneweaver.mid_project_audit import MidProjectAuditor, compute_speedup
from geneweaver.parser import encode_sequence_numpy
from geneweaver.tui_app import GeneWeaverTUI


class TestMidProjectAuditAndHeadroom:
    """Tests for Day 10 audit math, VRAM headroom capping, fallback behavior, and E2E reporting."""

    def test_compute_speedup_math_and_zero_guards(self):
        """Verify speedup computation and zero/non-positive guards."""
        assert compute_speedup(10.0, 0.05) == 200.0
        assert compute_speedup(1.5, 1.5) == 1.0
        assert compute_speedup(0.0, 1.0) == 0.0
        assert compute_speedup(1.0, 0.0) == 0.0
        assert compute_speedup(-1.0, 0.5) == 0.0

    def test_compute_safe_chunk_cap_bytes(self):
        """Verify VRAM headroom chunk-cap calculations and input validation."""
        # 4000 MB free, 70% headroom, 2 bytes/base -> 1400 MB -> capped at 128 MB hard limit
        cap_large = compute_safe_chunk_cap_bytes(
            free_vram_mb=4000.0,
            headroom_ratio=0.70,
            max_cap_bytes=128 * 1024 * 1024,
        )
        assert cap_large == 128 * 1024 * 1024

        # 20 MB free, 50% headroom, 2 bytes/base -> 5 MB
        cap_tight = compute_safe_chunk_cap_bytes(
            free_vram_mb=20.0,
            headroom_ratio=0.50,
            min_chunk_bytes=1_048_576,
            max_cap_bytes=128 * 1024 * 1024,
        )
        assert cap_tight == 5 * 1024 * 1024

        # Fallback when free_vram_mb is None (simulator / CPU-only)
        cap_sim = compute_safe_chunk_cap_bytes(free_vram_mb=None)
        assert cap_sim == 16 * 1024 * 1024

        # Invalid arguments
        with pytest.raises(ValueError, match="headroom_ratio"):
            compute_safe_chunk_cap_bytes(free_vram_mb=1000.0, headroom_ratio=1.2)

    def test_graceful_fallback_when_cuda_unavailable(self, tmp_path: Path):
        """Verify auditor handles CPU-only / uncompiled environments cleanly without crashing."""
        fake_env = CUDAEnvironmentReport(
            cuda_available=False,
            driver_version=None,
            devices=[],
            diagnostic_message="No CUDA GPU present (mocked).",
            kernel_compilation_ready=False,
            is_simulator=False,
        )

        auditor = MidProjectAuditor(guide_rna="GTCACCGTAGTTCATAGCGG", target_speedup=100.0)
        with patch.object(auditor, "inspect_environment", return_value=fake_env):
            report = auditor.run_full_audit(
                chunk_sizes_mb=[0.01],
                mismatch_thresholds=[0],
                stress_chunks_bytes=[4096],
            )

        assert report.cuda_available is False
        assert report.benchmark_executed is False
        assert report.benchmarks == []
        assert report.vram_stress_test.executed is False
        assert report.vram_stress_test.passed is False
        assert report.overall_passed is False

        out_json = auditor.export_report(report, tmp_path / "fallback_audit.json")
        assert out_json.is_file()
        loaded = json.loads(out_json.read_text(encoding="utf-8"))
        assert loaded["cuda_available"] is False

    def test_end_to_end_audit_and_vram_stress_report(self, tmp_path: Path):
        """Verify end-to-end audit execution, parity, stress test, and JSON report export."""
        auditor = MidProjectAuditor(guide_rna="GTCACCGTAGTTCATAGCGG", target_speedup=100.0)
        report = auditor.run_full_audit(
            chunk_sizes_mb=[0.005],
            mismatch_thresholds=[0, 2],
            stress_chunks_bytes=[2048, 4096, 8192],
            headroom_ratio=0.70,
        )

        assert report.cuda_available is True
        assert report.benchmark_executed is True
        assert report.all_parity_verified is True
        assert len(report.benchmarks) == 2

        stress = report.vram_stress_test
        assert stress.executed is True
        assert stress.oom_errors == 0
        assert stress.passed is True
        assert stress.reallocation_count >= 1  # Grew from 2048 -> 4096 -> 8192
        assert stress.total_steps == 3

        report_file = auditor.export_report(report, tmp_path / "day10_mid_project_audit.json")
        assert report_file.is_file()
        data = json.loads(report_file.read_text(encoding="utf-8"))
        assert data["audit_name"] == "GeneWeaver_Day10_Mid_Project_Audit"
        assert data["all_parity_verified"] is True
        assert data["vram_stress_test"]["passed"] is True


class TestDay6To9AuditFixes:
    """Verify code-audit fixes across baseline_cpu, memory_manager, cuda_kernel, and tui_app."""

    def test_cpu_align_sequence_accepts_uint8_ndarray(self):
        """Verify cpu_align_sequence works identically with numeric uint8 NumPy arrays."""
        guide = "GTCACCGTAGTTCATAGCGG"
        seq = "AAAA" + guide + "TTTT"
        arr = encode_sequence_numpy(seq, mode="numeric")

        res_arr = cpu_align_sequence(arr, guide, max_mismatches=0)
        res_str = cpu_align_sequence(seq, guide, max_mismatches=0)

        assert len(res_arr.hits) == len(res_str.hits) == 1
        assert res_arr.hits[0].offset == res_str.hits[0].offset == 4
        assert res_arr.hits[0].matched_sequence == guide

    def test_memory_pool_context_manager_and_reset(self):
        """Verify GPUMemoryBufferPool context manager, reset, and leak-free exit."""
        with GPUMemoryBufferPool(max_chunk_size=1024, max_guide_length=32) as pool:
            assert pool.is_allocated is True
            assert pool.peak_allocated_memory_mb > 0.0
            pool.reset()
            assert np.all(pool.pinned_out == 255)
            # Trigger reallocation
            reallocated = pool.ensure_capacity(chunk_len=2048, guide_len=20)
            assert reallocated is True
            assert pool.reallocation_count == 1

        # After __exit__, resources must be completely released
        assert pool.is_allocated is False
        assert pool.allocated_memory_mb == 0.0

    def test_cuda_kernel_pam_parity_and_mismatch_bound(self):
        """Verify GPUAlignmentHit includes NGG PAM metadata and rejects mismatch > 254."""
        guide = "GTCACCGTAGTTCATAGCGG"  # 20bp
        seq = "AAAA" + guide + "TGG" + "CCCC"
        res = gpu_align_sequence(seq, guide, max_mismatches=0, check_pam=True)

        assert len(res.hits) == 1
        assert res.hits[0].offset == 4
        assert res.hits[0].has_pam_ngg is True
        assert res.hits[0].pam_sequence == "TGG"

        with pytest.raises(ValueError, match="254"):
            gpu_align_sequence(seq, guide, max_mismatches=255)

    @pytest.mark.asyncio
    async def test_tui_real_fasta_streaming_integration(self, tmp_path: Path):
        """Verify GeneWeaverTUI streams a real FASTA through GenomicParser & GPU pool."""
        guide = "GTCACCGTAGTTCATAGCGG"
        fasta_file = tmp_path / "tui_test.fasta"
        fasta_file.write_text(f">chr_tui\n{'A' * 40}{guide}CGG{'T' * 40}\n", encoding="utf-8")

        app = GeneWeaverTUI(
            guide_rna=guide,
            execution_mode="Pooled CUDASIM",
            fasta_path=fasta_file,
            chunk_size_bytes=200,
            max_mismatches=1,
            use_gpu=True,
        )
        async with app.run_test() as pilot:
            await pilot.press("s")
            # Wait briefly for background scan task to finish
            if app._scan_task is not None:
                await app._scan_task
            await pilot.pause()

            assert app.total_hits_found >= 1
            assert app.total_bases_scanned >= 103
            assert app.current_status == "Scan Complete"
