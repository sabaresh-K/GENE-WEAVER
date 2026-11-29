"""Unit tests for the CRISPR on-target efficiency and Hsu-Zhang off-target scoring module."""

from __future__ import annotations

import numpy as np
import pytest

from geneweaver.scoring import (
    calculate_gc_content,
    compute_hsu_zhang_score,
    evaluate_on_target_efficiency,
    rank_off_target_hits,
)


class TestCRISPRScoring:
    """Test suite for GeneWeaver on-target efficiency and off-target specificity scoring."""

    def test_calculate_gc_content_string_and_array(self):
        """Test GC calculation for strings and uint8 numerical arrays."""
        # String test: 50% GC
        seq_str = "ATCGATCG"
        assert calculate_gc_content(seq_str) == 0.50

        # Empty string
        assert calculate_gc_content("") == 0.0

        # uint8 array test: A=1, C=2, G=3, T=4
        # 2 C's (2), 2 G's (3), 4 A/T's -> 4/8 = 50%
        arr_uint8 = np.array([1, 2, 3, 4, 1, 2, 3, 4], dtype=np.uint8)
        assert calculate_gc_content(arr_uint8) == 0.50

        # Empty array
        assert calculate_gc_content(np.array([], dtype=np.uint8)) == 0.0

    def test_evaluate_on_target_efficiency_optimal_guide(self):
        """Test on-target scoring on a balanced, optimal guide RNA."""
        # 20bp with 50% GC, no poly-T, ending in G
        optimal_guide = "GTCACCGTAGTTCATAGCGG"
        report = evaluate_on_target_efficiency(optimal_guide)

        assert report.length == 20
        assert 0.40 <= report.gc_content_fraction <= 0.65
        assert report.poly_t_tract_present is False
        assert report.predicted_efficiency_score >= 70.0
        assert report.recommendation_tier in ["EXCELLENT", "FAVORABLE"]

    def test_evaluate_on_target_efficiency_disqualified_poly_t(self):
        """Test that guides with 4+ consecutive Ts are disqualified due to Pol-III termination."""
        bad_guide = "ACGTACGTTTTTACGTACGT"
        report = evaluate_on_target_efficiency(bad_guide)

        assert report.poly_t_tract_present is True
        assert report.predicted_efficiency_score <= 15.0
        assert "DISQUALIFIED" in report.recommendation_tier

    def test_hsu_zhang_exact_match_score(self):
        """Test that an exact match receives a maximum Hsu-Zhang score of 100.0."""
        guide = "GTCACCGTAGTTCATAGCGG"
        target = "GTCACCGTAGTTCATAGCGG"
        report = compute_hsu_zhang_score(guide, target, pam_seq="CGG")

        assert report.mismatch_count == 0
        assert report.hsu_zhang_score == 100.0
        assert report.cfd_score == 1.0
        assert report.is_canonical_pam is True
        assert "Exact On-Target" in report.predicted_cleavage_risk

    def test_hsu_zhang_position_dependent_penalties(self):
        """Test that mismatches in PAM-proximal seed are penalized more heavily than 5' PAM-distal mismatches."""
        guide = "ACGTACGTACGTACGTACGT"

        # Distal mismatch (position 1: index 0)
        target_distal = "TCGTACGTACGTACGTACGT"
        score_distal = compute_hsu_zhang_score(guide, target_distal, pam_seq="CGG")

        # Seed mismatch (position 19: index 18)
        target_seed = "ACGTACGTACGTACGTACAT"
        score_seed = compute_hsu_zhang_score(guide, target_seed, pam_seq="CGG")

        assert score_distal.mismatch_count == 1
        assert score_seed.mismatch_count == 1
        # Seed mismatch must have a much lower cleavage score (higher penalty)
        assert score_distal.hsu_zhang_score > score_seed.hsu_zhang_score
        assert score_seed.seed_mismatches == 1
        assert score_distal.seed_mismatches == 0

    def test_hsu_zhang_non_canonical_pam_penalty(self):
        """Test that non-canonical PAMs (e.g. CCT instead of NGG) receive severe cleavage penalties."""
        guide = "GTCACCGTAGTTCATAGCGG"
        target = "GTCACCGTAGTTCATAGCGG"

        score_canonical = compute_hsu_zhang_score(guide, target, pam_seq="CGG")
        score_non_canonical = compute_hsu_zhang_score(guide, target, pam_seq="CCT")

        assert score_canonical.is_canonical_pam is True
        assert score_non_canonical.is_canonical_pam is False
        assert score_canonical.hsu_zhang_score > score_non_canonical.hsu_zhang_score * 10

    def test_rank_off_target_hits(self):
        """Test ranking a list of detected hits descending by cleavage risk."""
        guide = "GTCACCGTAGTTCATAGCGG"
        hits = [
            {"aligned_seq": "GTCACCGTAGTTCATAGCGG", "pam_sequence": "CGG"},  # Exact (100.0)
            {"aligned_seq": "ATCACCGTAGTTCATAGCGG", "pam_sequence": "CGG"},  # 1 mm distal
            {"aligned_seq": "ATCACCGTAGTTCATAGCGA", "pam_sequence": "CGG"},  # 2 mm
        ]

        ranked = rank_off_target_hits(hits, guide)
        assert len(ranked) == 3
        # Should be strictly descending
        assert ranked[0].hsu_zhang_score >= ranked[1].hsu_zhang_score >= ranked[2].hsu_zhang_score
        assert ranked[0].mismatch_count == 0
