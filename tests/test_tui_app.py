"""Unit and asynchronous UI tests for the GeneWeaver Textual TUI shell."""

from __future__ import annotations

import pytest
from textual.widgets import DataTable, ProgressBar, RichLog, Static

from geneweaver.tui_app import GeneWeaverTUI


@pytest.mark.asyncio
async def test_tui_app_mounts_cleanly():
    """Verify that GeneWeaverTUI mounts without layout or CSS rendering errors."""
    app = GeneWeaverTUI(guide_rna="GTCACCGTAGTTCATAGCGG")
    async with app.run_test() as pilot:
        # Check core widgets exist in DOM
        assert app.query_one("#header-title", Static) is not None
        assert app.query_one("#prog-stream", ProgressBar) is not None
        assert app.query_one("#prog-chunk", ProgressBar) is not None
        assert app.query_one("#val-bases", Static) is not None
        assert app.query_one("#dt-hits", DataTable) is not None
        assert app.query_one("#log-events", RichLog) is not None


@pytest.mark.asyncio
async def test_tui_app_progress_and_telemetry_updates():
    """Verify that reactive properties, progress bars, and data tables update cleanly."""
    app = GeneWeaverTUI(guide_rna="ACGTACGTACGTACGTACGT")
    async with app.run_test() as pilot:
        # Initial telemetry checks
        assert app.total_bases_scanned == 0
        assert app.total_hits_found == 0

        # Trigger manual reactive updates
        app.total_bases_scanned = 500_000
        app.total_hits_found = 3
        app.throughput_mb_s = 15.42
        app.current_status = "Aligning Chunk 02"

        await pilot.pause()

        val_bases = app.query_one("#val-bases", Static)
        assert "500,000 bp" in val_bases.content

        val_hits = app.query_one("#val-hits", Static)
        assert "3 loci" in val_hits.content

        val_tp = app.query_one("#val-throughput", Static)
        assert "15.42 MB/s" in val_tp.content

        val_stat = app.query_one("#val-status", Static)
        assert "Aligning Chunk 02" in val_stat.content

        # Test adding row to DataTable
        app.add_hit_record(
            chunk_idx=1,
            offset=1234,
            mismatches=1,
            seq="ACGTACGTACGTACGTACGA",
            pam="TGG",
        )
        dt = app.query_one("#dt-hits", DataTable)
        assert dt.row_count == 1


@pytest.mark.asyncio
async def test_tui_app_keyboard_shortcuts():
    """Verify keyboard shortcuts for reset ('r') and quit ('q')."""
    app = GeneWeaverTUI()
    async with app.run_test() as pilot:
        # Set dummy progress
        app.total_bases_scanned = 1_000_000
        app.total_hits_found = 10
        await pilot.pause()

        # Press 'r' to reset
        await pilot.press("r")
        await pilot.pause()

        assert app.total_bases_scanned == 0
        assert app.total_hits_found == 0
        assert app.current_status == "Reset"

        # Press 'q' to quit
        await pilot.press("q")
        await pilot.pause()
        assert app.is_running is False
