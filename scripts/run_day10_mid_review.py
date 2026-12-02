"""Day 10 CLI Script: GeneWeaver Mid-Project Audit & VRAM Stress Test.

Executes Phase 2 completion checks:
1. Inspects NVIDIA CUDA / CUDASIM environment and VRAM headroom.
2. Benchmarks `cpu_align_sequence` against `gpu_align_with_workspace` across
   configurable chunk sizes and mismatch thresholds, checking 100% parity
   and evaluating speedup against the 100x GPU target.
3. Streams escalating chunk sizes through `GPUMemoryBufferPool` under
   VRAM headroom caps to confirm zero `CUDA_OUT_OF_MEMORY` errors and zero leaks.
4. Prints a Mid-Project Review Scorecard and exports `benchmarks/day10_mid_project_audit.json`.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from geneweaver.mid_project_audit import MidProjectAuditor


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the Day 10 Mid-Project Review."""
    parser = argparse.ArgumentParser(
        description="GeneWeaver Day 10 Mid-Project Audit & VRAM Stress Test"
    )
    parser.add_argument(
        "--guide",
        type=str,
        default="GTCACCGTAGTTCATAGCGG",
        help="Target 20bp CRISPR guide RNA sequence (default: GTCACCGTAGTTCATAGCGG).",
    )
    parser.add_argument(
        "--chunk-sizes-mb",
        type=float,
        nargs="+",
        default=[0.02, 0.05],
        help="Chunk sizes in MB for CPU vs. GPU comparison (default: 0.02 0.05).",
    )
    parser.add_argument(
        "--mismatches",
        type=int,
        nargs="+",
        default=[0, 2],
        help="Mismatch thresholds to benchmark (default: 0 2).",
    )
    parser.add_argument(
        "--stress-sizes-kb",
        type=float,
        nargs="+",
        default=[16.0, 32.0, 64.0, 128.0],
        help="Escalating chunk sizes in KB for VRAM stress test (default: 16 32 64 128).",
    )
    parser.add_argument(
        "--headroom-ratio",
        type=float,
        default=0.70,
        help="Maximum fraction of free VRAM usable for workspace cap (default: 0.70).",
    )
    parser.add_argument(
        "--target-speedup",
        type=float,
        default=100.0,
        help="Target GPU speedup multiplier over CPU baseline (default: 100.0).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="benchmarks/day10_mid_project_audit.json",
        help="Output JSON report path (default: benchmarks/day10_mid_project_audit.json).",
    )
    parser.add_argument(
        "--run-tests",
        action="store_true",
        help="Run pytest verification prior to executing the benchmark audit.",
    )
    return parser.parse_args()


def _sep(char: str = "=", width: int = 92) -> None:
    print(char * width)


def main() -> int:
    """Execute the Day 10 Mid-Project Audit CLI workflow."""
    args = parse_args()

    _sep("=")
    print("      GeneWeaver: Day 10 Mid-Project Audit & VRAM Stress Test (Phase 2 Review)")
    _sep("=")

    if args.run_tests:
        print("[*] Running unit & integration test suite before audit...")
        proc = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=project_root)
        if proc.returncode != 0:
            print("[-] Test suite failed. Aborting mid-project audit.", file=sys.stderr)
            return 1
        print("[OK] Pre-audit pytest suite passed.\n")

    stress_bytes = [max(1024, int(kb * 1024)) for kb in args.stress_sizes_kb]
    auditor = MidProjectAuditor(
        guide_rna=args.guide,
        target_speedup=args.target_speedup,
    )

    env = auditor.inspect_environment()
    print(f"[*] Guide RNA Query        : {auditor.guide_rna}")
    print(f"[*] Target GPU Speedup     : {auditor.target_speedup:.1f}x")
    print(f"[*] CUDA Hardware/Sim      : {'YES' if env.cuda_available else 'NO'} (Simulator={env.is_simulator})")
    print(f"[*] Kernel Compile Ready   : {'YES' if env.kernel_compilation_ready else 'NO'}")
    print(f"[*] Diagnostic             : {env.diagnostic_message}")

    if not env.cuda_available or not env.kernel_compilation_ready:
        print("\n[!] CUDA runtime/compiler unavailable. Exporting diagnostic audit report.")
        print("    Tip: Run with NUMBA_ENABLE_CUDASIM=1 for full simulator validation:")
        print('    PowerShell: $env:NUMBA_ENABLE_CUDASIM="1"; python scripts/run_day10_mid_review.py')

    report = auditor.run_full_audit(
        chunk_sizes_mb=args.chunk_sizes_mb,
        mismatch_thresholds=args.mismatches,
        stress_chunks_bytes=stress_bytes,
        headroom_ratio=args.headroom_ratio,
    )

    # 1. CPU vs GPU Comparison Table
    print("\n" + "-" * 92)
    print("  1. CPU Baseline vs. Pooled GPU Alignment Benchmark")
    print("-" * 92)
    if report.benchmarks:
        print(
            f"{'Trial':<20} | {'MM':<2} | {'Parity':<6} | {'CPU MB/s':<9} | "
            f"{'GPU MB/s':<9} | {'Kern Spd':<9} | {'E2E Spd':<8}"
        )
        print("-" * 92)
        for b in report.benchmarks:
            parity_str = "PASS" if b.parity_verified else "FAIL"
            print(
                f"{b.trial_name:<20} | {b.max_mismatches:<2} | {parity_str:<6} | "
                f"{b.cpu_throughput_mb_s:<9.3f} | {b.gpu_throughput_mb_s:<9.3f} | "
                f"{b.kernel_speedup:<8.2f}x | {b.end_to_end_speedup:<7.2f}x"
            )
    else:
        print("  [Skipped] Benchmark did not execute because CUDA compilation/simulator was unavailable.")

    # 2. VRAM Stress Test Table
    stress = report.vram_stress_test
    print("\n" + "-" * 92)
    print("  2. VRAM Stress Test & Buffer Pool Headroom Audit")
    print("-" * 92)
    print(
        f"  Mode: {stress.execution_mode.upper()} | Safe Cap: {stress.safe_chunk_cap_mb:.2f} MB "
        f"(Headroom: {stress.headroom_ratio * 100:.0f}%) | Reallocs: {stress.reallocation_count} | OOMs: {stress.oom_errors}"
    )
    if stress.steps:
        print(
            f"{'Step':<5} | {'Req (KB)':<10} | {'Capped (KB)':<11} | {'Realloc':<7} | "
            f"{'Pool MB':<8} | {'Hits':<5} | {'Elapsed':<9}"
        )
        print("-" * 92)
        for st in stress.steps:
            print(
                f"{st.step_index:<5} | {st.requested_chunk_bytes / 1024:<10.1f} | "
                f"{st.capped_chunk_bytes / 1024:<11.1f} | {str(st.reallocated):<7} | "
                f"{st.workspace_allocated_mb:<8.3f} | {st.hits_found:<5} | {st.elapsed_ms:<7.2f}ms"
            )

    # 3. Export Report
    out_path = auditor.export_report(report, project_root / args.output)

    # 4. Mid-Project Scorecard
    print("\n")
    _sep("=")
    print("      DAY 10 MID-PROJECT REVIEW SCORECARD")
    _sep("=")
    parity_status = "PASS" if report.all_parity_verified else "FAIL"
    vram_status = "PASS" if stress.passed else "FAIL"
    if report.is_simulator:
        speedup_label = f"{report.max_kernel_speedup:.2f}x (CUDASIM mode - hardware required for 100x+)"
    else:
        speedup_label = (
            f"{report.max_kernel_speedup:.2f}x / {report.target_speedup:.1f}x "
            f"({'PASS' if report.speedup_target_met else 'BELOW TARGET'})"
        )

    print(f"  Device / Backend         : {report.device_name}")
    print(f"  CPU vs. GPU Parity       : {parity_status}")
    print(f"  Peak Kernel Speedup      : {speedup_label}")
    print(f"  VRAM Stress & Zero-Leak  : {vram_status} ({stress.notes})")
    print(f"  Overall Audit Status     : {'PASS' if report.overall_passed else 'FAIL'}")
    print(f"  Saved Audit Report       : {out_path.resolve()}")
    _sep("=")

    return 0 if report.overall_passed else 1


if __name__ == "__main__":
    sys.exit(main())
