"""Textual Terminal User Interface (TUI) application for GeneWeaver.

Provides:
- Warm light-toned interface (#FDFBF7 background, #FFF6F0 cards, #E07A5F accents).
- Dynamic progress tracking for genomic chunk ingestion and alignment.
- Real-time telemetry dashboard (scanned base pairs, detected hits, throughput).
- Live execution event log (`RichLog`) and scaffolded candidates `DataTable`.
- Seamless integration with `GenomicParser`, `GPUMemoryBufferPool`, `gpu_align_with_workspace`,
  and `CPUAligner`, plus a simulated demo mode when no FASTA file is supplied.
- Keyboard navigation (S=Start/Simulate, R=Reset, Q=Quit).
"""

from __future__ import annotations

import asyncio
import math
import time
from pathlib import Path
from typing import Any, Optional, Union

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.css.query import NoMatches
from textual.reactive import reactive
from textual.widgets import (
    DataTable,
    Footer,
    Header,
    ProgressBar,
    RichLog,
    Static,
)

TUI_CSS = """
Screen {
    background: #FDFBF7;
    color: #2D3142;
}

#header-panel {
    height: 3;
    background: #F7EBE1;
    color: #2D3142;
    padding: 0 1;
    border-bottom: solid #E07A5F;
}

#header-title {
    text-style: bold;
    color: #B84A39;
    width: 28;
}

#header-guide {
    width: 38;
    color: #4F5D75;
}

#header-mode {
    color: #2A9D8F;
    text-align: right;
}

#cards-panel {
    height: 5;
    margin: 1 1 0 1;
}

.status-card {
    height: 100%;
    background: #FFF6F0;
    border: solid #E8D3C5;
    padding: 0 1;
    margin: 0 1;
}

.card-title {
    color: #8D5B4C;
    text-style: bold;
}

.card-value {
    color: #2D3142;
    text-style: bold;
    text-align: center;
    margin-top: 1;
}

#progress-container {
    height: 7;
    margin: 1;
    padding: 1;
    background: #FFF6F0;
    border: solid #E8D3C5;
}

.progress-label {
    color: #4F5D75;
    text-style: bold;
}

ProgressBar {
    padding: 0;
    margin: 0 0 1 0;
}

Bar > .bar--bar {
    color: #E07A5F;
    background: #F2D5C4;
}

Bar > .bar--complete {
    color: #2A9D8F;
}

#split-view {
    height: 1fr;
    margin: 0 1 1 1;
}

#results-box {
    width: 55%;
    border: solid #E8D3C5;
    background: #FFFBF7;
    padding: 0;
}

#log-box {
    width: 45%;
    border: solid #E8D3C5;
    background: #FFFBF7;
    margin-left: 1;
}

.box-title {
    background: #F7EBE1;
    color: #B84A39;
    text-style: bold;
    padding: 0 1;
    border-bottom: solid #E8D3C5;
}

DataTable {
    background: #FFFBF7;
    color: #2D3142;
    height: 1fr;
}

DataTable > .datatable--header {
    background: #F3E5D8;
    color: #8D5B4C;
    text-style: bold;
}

RichLog {
    background: #FFFBF7;
    color: #2D3142;
    height: 1fr;
    padding: 0 1;
}
"""


class GeneWeaverTUI(App):
    """Textual TUI for GeneWeaver GPU-Accelerated CRISPR Alignment Engine."""

    CSS = TUI_CSS
    TITLE = "GeneWeaver"
    SUB_TITLE = "GPU-Accelerated CRISPR Alignment Engine"

    BINDINGS = [
        Binding("q", "quit", "Quit", show=True),
        Binding("s", "start_scan", "Start / Simulate Scan", show=True),
        Binding("r", "reset_scan", "Reset Progress", show=True),
    ]

    # Reactive attributes
    total_bases_scanned: reactive[int] = reactive(0)
    total_hits_found: reactive[int] = reactive(0)
    throughput_mb_s: reactive[float] = reactive(0.0)
    current_status: reactive[str] = reactive("Ready (Press 'S' to Start)")
    execution_mode: reactive[str] = reactive("GPU Buffer Pool (Numba CUDA)")
    guide_sequence: reactive[str] = reactive("GTCACCGTAGTTCATAGCGG")

    def __init__(
        self,
        guide_rna: str = "GTCACCGTAGTTCATAGCGG",
        execution_mode: str = "GPU Buffer Pool (Numba CUDA)",
        fasta_path: Optional[Union[str, Path]] = None,
        chunk_size_bytes: int = 200_000,
        max_mismatches: int = 3,
        use_gpu: bool = False,
        max_table_rows: int = 500,
        **kwargs: Any,
    ) -> None:
        """Initialize the GeneWeaver TUI.

        Args:
            guide_rna: Target CRISPR spacer query string.
            execution_mode: Display label for active compute backend.
            fasta_path: Optional path to a real FASTA file to stream via `GenomicParser`.
                        If omitted, runs an interactive simulated multi-chunk demo.
            chunk_size_bytes: Chunk buffer size in bytes for real FASTA streaming.
            max_mismatches: Max Hamming distance threshold for real FASTA scans.
            use_gpu: If True and `fasta_path` is provided, dispatches chunks to
                     `gpu_align_with_workspace` via `GPUMemoryBufferPool`.
            max_table_rows: Maximum candidate rows rendered in the UI `DataTable`.
        """
        super().__init__(**kwargs)
        self.guide_sequence = guide_rna.strip().upper()
        self.execution_mode = execution_mode
        self.fasta_path = Path(fasta_path) if fasta_path is not None else None
        self.chunk_size_bytes = max(1, int(chunk_size_bytes))
        self.max_mismatches = max(0, int(max_mismatches))
        self.use_gpu = use_gpu
        self.max_table_rows = max(1, int(max_table_rows))
        self.is_scanning = False
        self._scan_task: Optional[asyncio.Task[None]] = None

    def compose(self) -> ComposeResult:
        """Compose the primary layout."""
        yield Header(show_clock=True)

        # Header info panel
        with Horizontal(id="header-panel"):
            yield Static("GeneWeaver Alignment Shell", id="header-title")
            yield Static(f"Target gRNA: {self.guide_sequence}", id="header-guide")
            yield Static(f"Mode: {self.execution_mode}", id="header-mode")

        # Telemetry Status Cards
        with Horizontal(id="cards-panel"):
            with Vertical(classes="status-card"):
                yield Static("SCANNED BASES", classes="card-title")
                yield Static("0 bp", id="val-bases", classes="card-value")

            with Vertical(classes="status-card"):
                yield Static("CRISPR HITS", classes="card-title")
                yield Static("0 loci", id="val-hits", classes="card-value")

            with Vertical(classes="status-card"):
                yield Static("THROUGHPUT", classes="card-title")
                yield Static("0.00 MB/s", id="val-throughput", classes="card-value")

            with Vertical(classes="status-card"):
                yield Static("ENGINE STATUS", classes="card-title")
                yield Static("Idle", id="val-status", classes="card-value")

        # Dual Progress Bar Section
        with Vertical(id="progress-container"):
            yield Static("Genome Ingestion & Streaming Progress", classes="progress-label", id="lbl-prog-stream")
            yield ProgressBar(id="prog-stream", total=100, show_eta=True)
            yield Static("Chunk Alignment & Kernel Progress", classes="progress-label", id="lbl-prog-chunk")
            yield ProgressBar(id="prog-chunk", total=100, show_eta=False)

        # Main Bottom Split View: Candidates Table + Live Event Log
        with Horizontal(id="split-view"):
            with Vertical(id="results-box"):
                yield Static(
                    f"Detected CRISPR Target Loci (0..{self.max_mismatches} mismatches)",
                    classes="box-title",
                )
                yield DataTable(id="dt-hits")

            with Vertical(id="log-box"):
                yield Static("Live Pipeline & Transfer Event Log", classes="box-title")
                yield RichLog(id="log-events", highlight=True, markup=True)

        yield Footer()

    def on_mount(self) -> None:
        """Initialize widgets after mounting."""
        dt = self.query_one("#dt-hits", DataTable)
        dt.cursor_type = "row"
        dt.add_columns("Chunk", "Genomic Offset", "Mismatches", "Matched Sequence", "PAM")

        log = self.query_one("#log-events", RichLog)
        log.write("[bold #B84A39]GeneWeaver TUI Initialized[/]")
        log.write(f"Target CRISPR gRNA: [bold #E07A5F]{self.guide_sequence}[/] ({len(self.guide_sequence)}bp)")
        log.write(f"Active Execution Engine: [bold #2A9D8F]{self.execution_mode}[/]")
        if self.fasta_path is not None:
            log.write(f"Input FASTA Target: [bold #4F5D75]{self.fasta_path.name}[/]")
        log.write("Press [bold #2D3142]'s'[/] to start an alignment run, [bold #2D3142]'r'[/] to reset, [bold #2D3142]'q'[/] to quit.")

    async def on_unmount(self) -> None:
        """Ensure background scan tasks are cancelled cleanly when the app exits."""
        if self._scan_task and not self._scan_task.done():
            self._scan_task.cancel()
            try:
                await self._scan_task
            except asyncio.CancelledError:
                pass

    # Reactive watcher methods
    def watch_total_bases_scanned(self, val: int) -> None:
        try:
            self.query_one("#val-bases", Static).update(f"{val:,} bp")
        except NoMatches:
            pass

    def watch_total_hits_found(self, val: int) -> None:
        try:
            self.query_one("#val-hits", Static).update(f"{val} loci")
        except NoMatches:
            pass

    def watch_throughput_mb_s(self, val: float) -> None:
        try:
            self.query_one("#val-throughput", Static).update(f"{val:.2f} MB/s")
        except NoMatches:
            pass

    def watch_current_status(self, val: str) -> None:
        try:
            self.query_one("#val-status", Static).update(val)
        except NoMatches:
            pass

    # Action handlers
    def action_start_scan(self) -> None:
        """Trigger scan execution (real FASTA pipeline if configured, otherwise demo simulation)."""
        if self.is_scanning:
            self.log_message("[yellow]Scan is already running...[/]")
            return
        self.is_scanning = True
        self.current_status = "Scanning..."
        if self.fasta_path is not None:
            self._scan_task = asyncio.create_task(self._run_fasta_scan())
        else:
            self._scan_task = asyncio.create_task(self._run_scan_simulation())

    def action_reset_scan(self) -> None:
        """Reset progress and results table."""
        if self._scan_task and not self._scan_task.done():
            self._scan_task.cancel()
        self.is_scanning = False
        self.total_bases_scanned = 0
        self.total_hits_found = 0
        self.throughput_mb_s = 0.0
        self.current_status = "Reset"

        prog_stream = self.query_one("#prog-stream", ProgressBar)
        prog_stream.update(progress=0)
        prog_chunk = self.query_one("#prog-chunk", ProgressBar)
        prog_chunk.update(progress=0)

        dt = self.query_one("#dt-hits", DataTable)
        dt.clear()

        self.log_message("[#4F5D75]Telemetry and progress bars reset.[/]")

    def log_message(self, message: str) -> None:
        """Safely write a formatted message to the RichLog."""
        try:
            log = self.query_one("#log-events", RichLog)
            timestamp = time.strftime("%H:%M:%S")
            log.write(f"[{timestamp}] {message}")
        except NoMatches:
            pass

    def add_hit_record(
        self,
        chunk_idx: int,
        offset: int,
        mismatches: int,
        seq: str,
        pam: str = "CGG",
    ) -> None:
        """Add a detected hit to the DataTable (capping visible rows to protect UI responsiveness)."""
        try:
            self.total_hits_found += 1
            dt = self.query_one("#dt-hits", DataTable)
            if dt.row_count < self.max_table_rows:
                mm_style = "[bold #2A9D8F]0 (On-target)[/]" if mismatches == 0 else f"[#E07A5F]{mismatches} mm[/]"
                pam_display = pam if pam else "N/A"
                dt.add_row(f"Chunk {chunk_idx:02d}", f"{offset:,}", mm_style, seq, f"[bold]{pam_display}[/]")
        except NoMatches:
            pass

    async def _run_fasta_scan(self) -> None:
        """Stream a real FASTA file through `GenomicParser` and align via GPU pool or CPUAligner."""
        from geneweaver.aligner_cpu import CPUAligner
        from geneweaver.cuda_kernel import gpu_align_with_workspace
        from geneweaver.memory_manager import GPUMemoryBufferPool
        from geneweaver.parser import GenomicParser, encode_sequence_numpy

        if self.fasta_path is None or not self.fasta_path.is_file():
            self.current_status = "File Missing"
            self.log_message(f"[red]FASTA file not found: {self.fasta_path}[/]")
            self.is_scanning = False
            return

        workspace: Optional[GPUMemoryBufferPool] = None
        try:
            overlap = max(50, len(self.guide_sequence) - 1)
            parser = GenomicParser(filepath=self.fasta_path, chunk_size=self.chunk_size_bytes)
            file_bytes = self.fasta_path.stat().st_size
            est_chunks = max(1, math.ceil(file_bytes / max(1, self.chunk_size_bytes - overlap)))

            prog_stream = self.query_one("#prog-stream", ProgressBar)
            prog_chunk = self.query_one("#prog-chunk", ProgressBar)
            prog_stream.update(total=est_chunks, progress=0)

            guide_uint8 = encode_sequence_numpy(self.guide_sequence, mode="numeric")
            cpu_aligner = CPUAligner(
                guide_rna=self.guide_sequence,
                max_mismatches=self.max_mismatches,
                check_pam=True,
            )

            if self.use_gpu:
                workspace = GPUMemoryBufferPool(
                    max_chunk_size=self.chunk_size_bytes,
                    max_guide_length=max(32, len(guide_uint8)),
                )
                self.log_message(
                    f"[bold #2A9D8F]GPU Workspace allocated ({workspace.allocated_memory_mb:.2f} MB VRAM)[/]"
                )

            t_start = time.perf_counter()
            chunk_idx = 0

            for rec_id, offset, chunk_uint8 in parser.stream_chunks(
                chunk_size=self.chunk_size_bytes,
                overlap=overlap,
                return_format="numpy",
            ):
                chunk_idx += 1
                if chunk_idx > est_chunks:
                    prog_stream.update(total=chunk_idx)

                prog_chunk.update(total=100, progress=25)
                self.log_message(
                    f"Streaming Chunk {chunk_idx:02d} [{rec_id} @ {offset:,}] ({len(chunk_uint8) / 1024:.1f} KB)..."
                )

                if self.use_gpu and workspace is not None:
                    res = await asyncio.to_thread(
                        gpu_align_with_workspace,
                        workspace,
                        chunk_uint8,
                        guide_uint8,
                        self.max_mismatches,
                    )
                    bd = res.timing_breakdown
                    if bd is not None:
                        self.log_message(
                            f"  -> GPU H2D:{bd.h2d_time_ms:.2f}ms | Kernel:{bd.kernel_time_ms:.2f}ms | D2H:{bd.d2h_time_ms:.2f}ms"
                        )
                else:
                    res = await asyncio.to_thread(cpu_aligner.align_chunk, chunk_uint8)

                prog_chunk.update(progress=100)
                for hit in res.hits:
                    self.add_hit_record(
                        chunk_idx=chunk_idx,
                        offset=offset + hit.offset,
                        mismatches=hit.mismatch_count,
                        seq=hit.aligned_seq,
                        pam=hit.pam_sequence or "N/A",
                    )

                self.total_bases_scanned += len(chunk_uint8)
                elapsed = time.perf_counter() - t_start
                self.throughput_mb_s = (
                    (self.total_bases_scanned / (1024 * 1024)) / elapsed if elapsed > 0 else 0.0
                )
                prog_stream.update(progress=chunk_idx)

            prog_stream.update(total=max(1, chunk_idx), progress=max(1, chunk_idx))
            self.current_status = "Scan Complete"
            self.log_message(
                f"[bold #2A9D8F]Pipeline finished:[/] {self.total_bases_scanned:,} bp scanned, "
                f"{self.total_hits_found} hits identified."
            )
        except asyncio.CancelledError:
            self.log_message("[yellow]Scan operation was cancelled.[/]")
        except Exception as e:
            self.current_status = "Error"
            self.log_message(f"[red]Error during FASTA scan:[/] {e}")
        finally:
            if workspace is not None:
                workspace.cleanup()
            self.is_scanning = False

    async def _run_scan_simulation(self) -> None:
        """Simulate multi-chunk alignment with async progress updates."""
        try:
            self.log_message("[bold #2A9D8F]Starting alignment pipeline...[/]")
            num_chunks = 5
            chunk_size = 200_000  # 200 KB per chunk
            prog_stream = self.query_one("#prog-stream", ProgressBar)
            prog_chunk = self.query_one("#prog-chunk", ProgressBar)

            prog_stream.update(total=num_chunks, progress=0)
            t_start = time.perf_counter()

            for c_idx in range(1, num_chunks + 1):
                self.log_message(f"Ingesting & transferring Chunk {c_idx:02d} ({chunk_size / 1024:.0f} KB)...")
                prog_chunk.update(total=100, progress=0)

                # Simulate sub-chunk kernel progress
                for step in range(1, 6):
                    await asyncio.sleep(0.06)
                    prog_chunk.update(progress=step * 20)

                # Simulated mock hits
                sim_offset = (c_idx - 1) * chunk_size + 42_150
                mm = (c_idx - 1) % 3
                self.add_hit_record(
                    chunk_idx=c_idx,
                    offset=sim_offset,
                    mismatches=mm,
                    seq=self.guide_sequence if mm == 0 else "ATCACCGTAGTTCATAGCGG",
                    pam="CGG",
                )

                self.total_bases_scanned += chunk_size
                elapsed = time.perf_counter() - t_start
                self.throughput_mb_s = (self.total_bases_scanned / (1024 * 1024)) / elapsed if elapsed > 0 else 0.0

                prog_stream.update(progress=c_idx)
                self.log_message(f"[#2A9D8F]Chunk {c_idx:02d} complete.[/] Throughput: {self.throughput_mb_s:.2f} MB/s")

            self.current_status = "Scan Complete"
            self.log_message(f"[bold #2A9D8F]Pipeline finished:[/] {self.total_bases_scanned:,} bp scanned, {self.total_hits_found} hits identified.")
        except asyncio.CancelledError:
            self.log_message("[yellow]Scan operation was cancelled.[/]")
        except Exception as e:
            self.log_message(f"[red]Error during scan:[/] {e}")
        finally:
            self.is_scanning = False
