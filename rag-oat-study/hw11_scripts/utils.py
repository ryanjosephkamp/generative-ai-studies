# ======================================================================
# Author: Ryan Kamp
# Affiliation: Department of Computer Science, University of Cincinnati
# Location: Cincinnati, OH, USA
# GitHub: https://github.com/ryanjosephkamp
# Course: CS6078 Generative AI
# Assignment: Assignment 11 – Retrieval-Augmented Generation (RAG)
# Date: March 13, 2026
# utils.py
# ======================================================================

"""
Shared utilities for the HW11 RAG Parametric Sweep project.
Provides project paths, timestamps, printout capture, and formatting helpers.
"""

import sys
import io
import os
from pathlib import Path
from datetime import datetime


# ── Project paths ───────────────────────────────────────────────────────

def get_project_root() -> Path:
    """Returns the absolute path to the kamp_hw11/ directory."""
    return Path(__file__).resolve().parent.parent


def get_timestamp() -> str:
    """Returns current timestamp as YYYYMMDD_HHMMSS."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# ── Directory setup ─────────────────────────────────────────────────────

def setup_experiment_dir(timestamp: str) -> Path:
    """Creates hw11_experiments/exp_<timestamp>/ and returns the path."""
    exp_dir = get_project_root() / "hw11_experiments" / f"exp_{timestamp}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    return exp_dir


def setup_printout_dir() -> Path:
    """Ensures hw11_printouts/ exists and returns the path."""
    printout_dir = get_project_root() / "hw11_printouts"
    printout_dir.mkdir(parents=True, exist_ok=True)
    return printout_dir


def setup_text_stats_dir(doc_name: str) -> Path:
    """Creates hw11_text_stats/<doc_name>/ and returns the path."""
    stats_dir = get_project_root() / "hw11_text_stats" / doc_name
    stats_dir.mkdir(parents=True, exist_ok=True)
    return stats_dir


# ── Header printing ────────────────────────────────────────────────────

PRINTOUT_HEADER_TEMPLATE = """\
======================================================================
Author: Ryan Kamp
Affiliation: Department of Computer Science, University of Cincinnati
Location: Cincinnati, OH, USA
GitHub: https://github.com/ryanjosephkamp
Course: CS6078 Generative AI
Assignment: Assignment 11 – Retrieval-Augmented Generation (RAG)
Date: March 13, 2026
{script_name}.py Printout
======================================================================"""


def print_header(script_name: str) -> str:
    """Prints the printout header to console and returns it as a string."""
    header = PRINTOUT_HEADER_TEMPLATE.format(script_name=script_name)
    print(header)
    return header


# ── Section formatting ──────────────────────────────────────────────────

def section_header(title: str) -> str:
    """
    Returns a formatted section separator for console output and prints it.

    Example output:
    ══════════════════════════════════════════════════════════════════════
    ║  SECTION TITLE
    ══════════════════════════════════════════════════════════════════════
    """
    width = 70
    line = "=" * width
    text = f"||  {title.upper()}"
    header_str = f"\n{line}\n{text}\n{line}"
    print(header_str)
    return header_str


# ── Printout capture ────────────────────────────────────────────────────

class PrintoutCapture:
    """
    Captures all print output to both the console and an internal buffer.
    Supports embedding figure references into the saved markdown output.

    Usage:
        capture = PrintoutCapture()
        capture.start()
        print("Hello")  # goes to console AND buffer
        capture.add_figure("path/to/fig.png", "My caption")
        capture.stop()
        capture.save(Path("output.md"))
    """

    def __init__(self):
        self._buffer = io.StringIO()
        self._figures = []          # list of (position_marker, path, caption)
        self._original_stdout = None
        self._tee = None
        self._figure_counter = 0

    def start(self):
        """Begin capturing stdout."""
        self._original_stdout = sys.stdout
        self._tee = _TeeWriter(self._original_stdout, self._buffer)
        sys.stdout = self._tee

    def stop(self):
        """Stop capturing stdout and restore original."""
        if self._original_stdout is not None:
            sys.stdout = self._original_stdout
            self._original_stdout = None
            self._tee = None

    def add_figure(self, fig_path: str, caption: str):
        """
        Records a figure reference. Inserts a placeholder in the buffer
        that will be replaced with a markdown image embed when saved.
        """
        self._figure_counter += 1
        marker = f"__FIGURE_{self._figure_counter}__"
        self._figures.append((marker, fig_path, caption))
        # Print the marker so it appears in the buffer at the right location
        print(f"\n{marker}\n")

    def get_text(self) -> str:
        """Returns the captured text so far."""
        return self._buffer.getvalue()

    def save(self, filepath: Path):
        """
        Writes the captured output as a markdown file with embedded images.
        Figure placeholders are replaced with markdown image syntax.
        """
        content = self._buffer.getvalue()

        # Replace figure placeholders with markdown image embeds
        for marker, fig_path, caption in self._figures:
            # Use relative path from the printout file to the figure
            try:
                fig_rel = os.path.relpath(fig_path, filepath.parent)
            except ValueError:
                fig_rel = fig_path
            image_md = f"![{caption}]({fig_rel})\n\n*{caption}*"
            content = content.replace(marker, image_md)

        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        return False


class _TeeWriter:
    """Writes to two streams simultaneously."""

    def __init__(self, stream1, stream2):
        self._stream1 = stream1
        self._stream2 = stream2

    def write(self, data):
        self._stream1.write(data)
        self._stream2.write(data)

    def flush(self):
        self._stream1.flush()
        self._stream2.flush()

    # Support attributes that some libraries check for (e.g., encoding)
    def __getattr__(self, name):
        return getattr(self._stream1, name)
