"""Day 9 CLI runner launching the GeneWeaver interactive Textual TUI demo.

Demonstrates warm light-toned UI styling, dual progress bars, real-time telemetry,
live logging, and results table population.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add project root to sys.path
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from geneweaver.tui_app import GeneWeaverTUI


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="GeneWeaver Day 9 Interactive Textual TUI Shell Demo"
    )
    parser.add_argument(
        "--guide",
        type=str,
        default="GTCACCGTAGTTCATAGCGG",
        help="Target CRISPR guide RNA (default: 20nt SpCas9 prototype).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="GPU Buffer Pool (Numba CUDA)",
        help="Display label for execution mode (e.g. CPU Baseline / GPU Kernel / GPU Buffer Pool).",
    )
    return parser.parse_args()


def main() -> None:
    """Launch the GeneWeaver TUI."""
    args = parse_args()
    app = GeneWeaverTUI(
        guide_rna=args.guide,
        execution_mode=args.mode,
    )
    app.run()


if __name__ == "__main__":
    main()
