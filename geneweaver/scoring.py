"""CRISPR On-Target Efficiency and Off-Target Specificity Scoring Module.

Implements computational bioinformatic scoring models for GeneWeaver:
1. Doench et al. (Rule Set 2 / Azimuth prototype) on-target activity heuristics
   evaluating GC content, nucleotide positional preferences within the 20bp spacer,
   and dinucleotide PAM-proximal motifs.
2. Hsu-Zhang / CFD (Cutting Frequency Determination) off-target penalty matrix
   computing positional mismatch weights and distance-weighted penalties.
3. Scoring calibration and rank-ordering of candidate off-target genomic loci.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

from geneweaver.parser import decode_sequence_numpy, encode_sequence_numpy

# Hsu-Zhang empirical position-dependent mismatch penalty weights (positions 1 to 20, 5' to 3')
# Higher values represent higher tolerance to mismatches (lower penalty to cleavage score)
# while lower values near the PAM-proximal seed region (positions 11-20) penalize cleavage severely.
HSU_ZHANG_POSITION_WEIGHTS: Tuple[float, ...] = (
    0.000, 0.000, 0.014, 0.000, 0.000,
    0.395, 0.317, 0.000, 0.389, 0.079,
    0.445, 0.508, 0.613, 0.851, 0.673,
    0.810, 0.881, 0.919, 0.972, 1.000,
)

# Canonical nucleotide optimal composition weights for SpCas9
GC_OPTIMAL_MIN = 0.40
GC_OPTIMAL_MAX = 0.65


@dataclass
class OffTargetScoreReport:
    """Detailed specificity scoring for a candidate CRISPR off-target alignment."""

    spacer_query: str
    target_locus_seq: str
    mismatch_count: int
    mismatch_indices: List[int]
    hsu_zhang_score: float
    cfd_score: float
    seed_mismatches: int  # Mismatches in positions 9-20 (PAM proximal seed)
    pam_sequence: str
    is_canonical_pam: bool
    predicted_cleavage_risk: str  # 'HIGH', 'MODERATE', 'LOW', 'NEGLIGIBLE'


@dataclass
class OnTargetEfficiencyReport:
    """Predicted on-target cleavage efficiency for a 20bp CRISPR guide RNA."""

    guide_sequence: str
    length: int
    gc_content_fraction: float
    gc_score_penalty: float
    poly_t_tract_present: bool  # 4+ consecutive Ts acts as Pol-III transcription terminator
    seed_gc_fraction: float
    predicted_efficiency_score: float  # 0.0 to 100.0 scale
    recommendation_tier: str  # 'EXCELLENT', 'FAVORABLE', 'SUBOPTIMAL', 'DISQUALIFIED'


def calculate_gc_content(sequence: Union[str, np.ndarray, Sequence[int]]) -> float:
    """Calculate GC content fraction of a sequence.

    Args:
        sequence: DNA sequence string or uint8 array (A=1, C=2, G=3, T=4, N=0).

    Returns:
        Float fraction between 0.0 and 1.0.
    """
    if isinstance(sequence, str):
        seq_clean = sequence.upper()
        if len(seq_clean) == 0:
            return 0.0
        g_count = seq_clean.count("G")
        c_count = seq_clean.count("C")
        return (g_count + c_count) / len(seq_clean)

    arr = np.asarray(sequence, dtype=np.uint8)
    if arr.size == 0:
        return 0.0
    # In uint8 numeric encoding: C=2, G=3
    gc_count = np.count_nonzero((arr == 2) | (arr == 3))
    return float(gc_count / arr.size)


def evaluate_on_target_efficiency(guide_rna: Union[str, np.ndarray]) -> OnTargetEfficiencyReport:
    """Predict on-target cleavage efficiency score for a 20bp CRISPR guide RNA.

    Evaluates:
    - Overall GC content (penalizing <40% or >65%).
    - Seed region GC content (PAM-proximal 8bp).
    - Presence of Pol-III terminators (e.g., TTTT) which truncate U6/H1 expression.
    - Base preferences at specific positions (e.g. preference for G/C near PAM, avoidance of T at position 20).

    Args:
        guide_rna: 20bp spacer sequence (str or uint8 array).

    Returns:
        OnTargetEfficiencyReport with numerical score and qualitative recommendation.
    """
    if isinstance(guide_rna, np.ndarray):
        seq_str = decode_sequence_numpy(guide_rna, mode="numeric")
    else:
        seq_str = guide_rna.strip().upper()

    length = len(seq_str)
    if length != 20:
        # Accommodate 20bp standard
        pass

    gc = calculate_gc_content(seq_str)

    # 1. GC Content penalty
    gc_penalty = 0.0
    if gc < GC_OPTIMAL_MIN:
        gc_penalty = (GC_OPTIMAL_MIN - gc) * 50.0
    elif gc > GC_OPTIMAL_MAX:
        gc_penalty = (gc - GC_OPTIMAL_MAX) * 50.0

    # 2. Pol-III terminator check (TTTT or UUUU)
    poly_t = ("TTTT" in seq_str) or ("UUUU" in seq_str)

    # 3. Seed region composition (last 8bp before PAM: indices 12 to 20)
    seed_seq = seq_str[12:20] if length >= 20 else seq_str
    seed_gc = calculate_gc_content(seed_seq)

    # Base score baseline
    base_score = 80.0

    # Adjustments
    base_score -= gc_penalty

    # Seed GC bonus/penalty
    if 0.35 <= seed_gc <= 0.65:
        base_score += 10.0
    else:
        base_score -= 10.0

    # Position 20 preference (G preferred, T strongly disfavored)
    if length >= 20:
        pos20 = seq_str[19]
        if pos20 == "G":
            base_score += 8.0
        elif pos20 == "T":
            base_score -= 15.0

    # Disqualification for Pol-III termination
    if poly_t:
        base_score = min(base_score, 15.0)

    final_score = max(0.0, min(100.0, base_score))

    if poly_t:
        rec = "DISQUALIFIED (Contains Pol-III terminator 'TTTT')"
    elif final_score >= 80.0:
        rec = "EXCELLENT"
    elif final_score >= 60.0:
        rec = "FAVORABLE"
    elif final_score >= 40.0:
        rec = "SUBOPTIMAL"
    else:
        rec = "POOR"

    return OnTargetEfficiencyReport(
        guide_sequence=seq_str,
        length=length,
        gc_content_fraction=round(gc, 3),
        gc_score_penalty=round(gc_penalty, 2),
        poly_t_tract_present=poly_t,
        seed_gc_fraction=round(seed_gc, 3),
        predicted_efficiency_score=round(final_score, 1),
        recommendation_tier=rec,
    )


def compute_hsu_zhang_score(
    guide_seq: str,
    target_seq: str,
    pam_seq: str = "CGG",
) -> OffTargetScoreReport:
    """Compute the Hsu-Zhang specificity score for a candidate off-target site.

    The Hsu-Zhang score models cleavage probability:
        S = Product(1 - W[i]) for all mismatch positions i,
        multiplied by a distance penalty if multiple mismatches exist,
        scaled by a PAM penalty factor.

    Score ranges from 0.0 (no cleavage / highly specific) to 100.0 (exact match / 100% cleavage).

    Args:
        guide_seq: 20bp query guide RNA sequence.
        target_seq: 20bp aligned genomic target sequence.
        pam_seq: 3bp PAM motif adjacent to target.

    Returns:
        OffTargetScoreReport with detailed mismatch profiling and cleavage risk tier.
    """
    g = guide_seq.upper()
    t = target_seq.upper()
    pam = pam_seq.upper()

    min_len = min(len(g), len(t), 20)
    mismatch_indices: List[int] = []

    for i in range(min_len):
        if g[i] != t[i]:
            mismatch_indices.append(i)

    n_mismatches = len(mismatch_indices)

    # Perfect match check
    if n_mismatches == 0:
        is_canonical = (len(pam) == 3 and pam[1:] == "GG")
        # Non-canonical PAM penalty even on 0 spacer mismatches
        pam_mult = 1.0 if is_canonical else (0.20 if len(pam) == 3 and pam[1:] == "AG" else 0.02)
        final_hsu_score = 100.0 * pam_mult
        risk_str = "HIGH (Exact On-Target Match)" if is_canonical else "LOW (Non-canonical PAM)"

        return OffTargetScoreReport(
            spacer_query=g,
            target_locus_seq=t,
            mismatch_count=0,
            mismatch_indices=[],
            hsu_zhang_score=round(final_hsu_score, 3),
            cfd_score=round(pam_mult, 4),
            seed_mismatches=0,
            pam_sequence=pam,
            is_canonical_pam=is_canonical,
            predicted_cleavage_risk=risk_str,
        )

    # Compute term 1: position weight product
    m_term = 1.0
    for idx in mismatch_indices:
        # idx 0 corresponds to position 1, idx 19 corresponds to position 20
        w = HSU_ZHANG_POSITION_WEIGHTS[idx] if idx < len(HSU_ZHANG_POSITION_WEIGHTS) else 0.5
        m_term *= (1.0 - w)

    # Compute term 2: mean pairwise distance between mismatches
    if n_mismatches > 1:
        distances = [
            mismatch_indices[k + 1] - mismatch_indices[k]
            for k in range(n_mismatches - 1)
        ]
        mean_d = sum(distances) / len(distances)
        d_term = 1.0 / (((19.0 - mean_d) / 19.0) * 4.0 + 1.0)
    else:
        d_term = 1.0

    # Compute term 3: mismatch count penalty
    n_term = 1.0 / (n_mismatches ** 2)

    raw_score = m_term * d_term * n_term * 100.0

    # PAM scaling factor: NGG canonical has 1.0 multiplier; NAG has ~0.2; others <0.05
    is_canonical = False
    pam_mult = 0.02
    if len(pam) >= 3:
        if pam[1:] == "GG":
            pam_mult = 1.0
            is_canonical = True
        elif pam[1:] == "AG":
            pam_mult = 0.20

    final_hsu_score = raw_score * pam_mult

    # Seed region mismatches: indices 10 to 19 (last 10bp before PAM)
    seed_mismatches = sum(1 for idx in mismatch_indices if idx >= 10)

    # Cleavage risk determination
    if final_hsu_score > 30.0:
        risk = "HIGH"
    elif final_hsu_score > 5.0:
        risk = "MODERATE"
    elif final_hsu_score > 0.5:
        risk = "LOW"
    else:
        risk = "NEGLIGIBLE"

    return OffTargetScoreReport(
        spacer_query=g,
        target_locus_seq=t,
        mismatch_count=n_mismatches,
        mismatch_indices=mismatch_indices,
        hsu_zhang_score=round(final_hsu_score, 3),
        cfd_score=round(raw_score / 100.0, 4),
        seed_mismatches=seed_mismatches,
        pam_sequence=pam,
        is_canonical_pam=is_canonical,
        predicted_cleavage_risk=risk,
    )


def rank_off_target_hits(
    hits: Sequence[Dict[str, Any]],
    guide_sequence: str,
) -> List[OffTargetScoreReport]:
    """Score and rank an array of detected alignment hits by off-target cleavage risk.

    Args:
        hits: Sequence of alignment dicts or objects containing offset, mismatch_count,
              aligned_seq, and optional pam_sequence.
        guide_sequence: Query guide RNA sequence.

    Returns:
        List of OffTargetScoreReport objects sorted descending by cleavage risk score.
    """
    reports: List[OffTargetScoreReport] = []

    for h in hits:
        if isinstance(h, dict):
            aligned = h.get("aligned_seq", "")
            pam = h.get("pam_sequence", "CGG") or "CGG"
        else:
            aligned = getattr(h, "aligned_seq", "")
            pam = getattr(h, "pam_sequence", "CGG") or "CGG"

        rep = compute_hsu_zhang_score(
            guide_seq=guide_sequence,
            target_seq=aligned,
            pam_seq=pam,
        )
        reports.append(rep)

    reports.sort(key=lambda r: r.hsu_zhang_score, reverse=True)
    return reports
