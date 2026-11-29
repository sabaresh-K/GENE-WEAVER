"""GeneWeaver Comprehensive Analysis & Alignment Pipeline Runner.

Integrates FASTA ingestion, GPU memory buffer pooling, Numba CUDA / CPU sliding-window
alignment, Doench on-target efficiency, and Hsu-Zhang off-target cleavage risk scoring.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

# Ensure project root is in sys.path
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from geneweaver.aligner_cpu import CPUAligner
from geneweaver.cuda_kernel import gpu_align_sequence, gpu_align_with_workspace
from geneweaver.memory_manager import GPUMemoryBufferPool
from geneweaver.parser import GenomicParser, encode_sequence_numpy
from geneweaver.scoring import (
    evaluate_on_target_efficiency,
    rank_off_target_hits,
)
from geneweaver.utils import generate_mock_fasta


def parse_args() -> argparse.Namespace:
    """Parse CLI pipeline arguments."""
    parser = argparse.ArgumentParser(
        description="GeneWeaver End-to-End CRISPR Alignment & Specificity Engine"
    )
    parser.add_argument(
        "--fasta",
        type=str,
        default="genome_reference.fasta",
        help="Input genomic FASTA file (default: genome_reference.fasta).",
    )
    parser.add_argument(
        "--guide",
        type=str,
        default="GTCACCGTAGTTCATAGCGG",
        help="Query CRISPR guide RNA sequence (default: 20nt SpCas9 target).",
    )
    parser.add_argument(
        "--max-mismatches",
        type=int,
        default=3,
        help="Maximum allowable Hamming distance mismatches (default: 3).",
    )
    parser.add_argument(
        "--chunk-size-mb",
        type=float,
        default=1.0,
        help="Streaming chunk buffer size in Megabytes (default: 1.0 MB).",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=50,
        help="Sequence overlap between chunks in base pairs (default: 50 bp).",
    )
    parser.add_argument(
        "--engine",
        type=str,
        choices=["cpu", "gpu", "gpu-pooled"],
        default="cpu",
        help="Alignment computation engine (default: cpu).",
    )
    parser.add_argument(
        "--output-report",
        type=str,
        default="alignment_scoring_report.json",
        help="Destination JSON report file (default: alignment_scoring_report.json).",
    )
    return parser.parse_args()


def main() -> int:
    """Execute the full alignment and bioinformatic scoring pipeline."""
    args = parse_args()

    guide_seq = args.guide.strip().upper()
    fasta_path = Path(args.fasta)
    chunk_bytes = int(args.chunk_size_mb * 1024 * 1024)

    print("=" * 84)
    print("      GeneWeaver: Comprehensive CRISPR Alignment & Scoring Pipeline")
    print("=" * 84)
    print(f"[*] Target Guide RNA   : {guide_seq} (len: {len(guide_seq)} bp)")
    print(f"[*] Engine Selection   : {args.engine.upper()}")
    print(f"[*] Max Mismatches     : {args.max_mismatches}")
    print(f"[*] Chunk Buffer Size  : {args.chunk_size_mb:.2f} MB ({chunk_bytes:,} bytes)")
    print(f"[*] Overlap Window     : {args.overlap} bp")

    # 1. On-Target Efficiency Assessment
    print("\n" + "-" * 84)
    print("  Phase 1: Computational On-Target Efficiency Prediction")
    print("-" * 84)
    on_target = evaluate_on_target_efficiency(guide_seq)
    print(f"  - GC Content           : {on_target.gc_content_fraction * 100:.1f}%")
    print(f"  - Seed Region GC       : {on_target.seed_gc_fraction * 100:.1f}%")
    print(f"  - Pol-III Terminator   : {'YES (TTTT present)' if on_target.poly_t_tract_present else 'None (Clean)'}")
    print(f"  - Predicted Efficiency : {on_target.predicted_efficiency_score:.1f} / 100.0")
    print(f"  - Recommendation Tier  : {on_target.recommendation_tier}")

    # 2. Data Preparation / Mock Ingestion
    if not fasta_path.is_file():
        print(f"\n[*] Generating reference chromosome dataset '{fasta_path.name}' (5.0 MB)...")
        generate_mock_fasta(
            filename=fasta_path,
            num_megabases=5.0,
            guide_rnas=[guide_seq],
            num_targets=25,
            mismatch_distribution={0: 0.4, 1: 0.3, 2: 0.2, 3: 0.1},
        )
        print("[OK] Dataset ready.")

    # 3. Stream Chunks & Alignment
    print("\n" + "-" * 84)
    print(f"  Phase 2: Streaming Genomic Alignment ({args.engine.upper()})")
    print("-" * 84)

    parser = GenomicParser(fasta_path)
    all_raw_hits = []
    total_bases = 0
    t_start = time.perf_counter()

    guide_uint8 = encode_sequence_numpy(guide_seq, mode="numeric")

    # Initialize engine
    if args.engine == "cpu":
        cpu_aligner = CPUAligner(guide_rna=guide_seq, max_mismatches=args.max_mismatches, check_pam=True)
    elif args.engine == "gpu-pooled":
        workspace = GPUMemoryBufferPool(max_chunk_size=chunk_bytes, max_guide_length=len(guide_uint8))

    chunk_count = 0
    for rec_id, offset, chunk_buf in parser.stream_chunks(
        chunk_size=chunk_bytes,
        overlap=args.overlap,
        return_format="numpy",
    ):
        chunk_count += 1
        total_bases += len(chunk_buf)

        if args.engine == "cpu":
            res = cpu_aligner.align_chunk(chunk_buf)
            hits = res.hits
        elif args.engine == "gpu":
            res_gpu = gpu_align_sequence(chunk_buf, guide_uint8, max_mismatches=args.max_mismatches)
            hits = res_gpu.hits
        elif args.engine == "gpu-pooled":
            res_pool = gpu_align_with_workspace(workspace, chunk_buf, guide_uint8, max_mismatches=args.max_mismatches)
            hits = res_pool.hits

        for h in hits:
            all_raw_hits.append({
                "chunk": chunk_count,
                "global_offset": offset + h.offset,
                "mismatch_count": h.mismatch_count,
                "aligned_seq": h.aligned_seq,
                "pam_sequence": getattr(h, "pam_sequence", "CGG") or "CGG",
            })

        print(f"  Chunk {chunk_count:02d} [{rec_id}] : Processed {len(chunk_buf):,} bases | Hits: {len(hits)}")

    elapsed = time.perf_counter() - t_start
    throughput = (total_bases / (1024 * 1024)) / elapsed if elapsed > 0 else 0.0

    print(f"\n[OK] Alignment Completed in {elapsed:.3f}s. Effective Throughput: {throughput:.2f} MB/s")
    print(f"     Total Bases: {total_bases:,} bp | Total Hits Identified: {len(all_raw_hits)}")

    # 4. Off-Target Cleavage Specificity Scoring
    print("\n" + "-" * 84)
    print("  Phase 3: Off-Target Specificity Ranking (Hsu-Zhang & CFD)")
    print("-" * 84)

    ranked_reports = rank_off_target_hits(all_raw_hits, guide_seq)

    print(f"{'Rank':<5} | {'Global Offset':<14} | {'Mismatches':<10} | {'Hsu Score':<10} | {'Cleavage Risk':<15}")
    print("-" * 84)
    for idx, (raw_hit, rep) in enumerate(zip(all_raw_hits[:10], ranked_reports[:10]), start=1):
        print(
            f"{idx:<5} | {raw_hit['global_offset']:<14,} | {rep.mismatch_count:<10} | "
            f"{rep.hsu_zhang_score:<10.3f} | {rep.predicted_cleavage_risk:<15}"
        )

    # 5. Export JSON Report
    out_file = project_root / args.output_report
    final_payload = {
        "guide_rna": guide_seq,
        "engine": args.engine,
        "total_bases_scanned": total_bases,
        "elapsed_seconds": round(elapsed, 4),
        "throughput_mb_s": round(throughput, 2),
        "on_target_efficiency": asdict(on_target),
        "candidate_hits_count": len(all_raw_hits),
        "top_off_target_hits": [asdict(r) for r in ranked_reports[:50]],
    }
    with open(out_file, "w", encoding="utf-8") as jf:
        json.dump(final_payload, jf, indent=2)

    print(f"\n[OK] Complete Pipeline Summary Report exported to: {out_file.resolve()}")
    print("=" * 84)
    return 0


if __name__ == "__main__":
    sys.exit(main())
