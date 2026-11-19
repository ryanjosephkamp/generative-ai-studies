# hw15_scripts/implementation_scripts/hw15_data_utils.py
"""
HW15 Data Utilities — CSV helpers, audio I/O, TeeLogger, checkpointing, ZIP bundling.

Shared utility module used by all HW15 experiment notebooks and scripts.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import csv
import gc
import json
import os
import sys
import time
import zipfile

import numpy as np
import scipy.io.wavfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Project paths ──
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
EXPERIMENTS_DIR = PROJECT_ROOT / "hw15_experiments"
PRINTOUTS_DIR = PROJECT_ROOT / "hw15_printouts"
CHECKPOINT_PATH = EXPERIMENTS_DIR / "checkpoint.json"

SAMPLE_RATE = 16000  # All three pipelines output 16 kHz audio


# ═══════════════════════════════════════════════════════════════════════════════
# Timing
# ═══════════════════════════════════════════════════════════════════════════════

@contextmanager
def timer(label=""):
    """Context manager for wall-clock timing. Yields a dict with 'elapsed' after exit."""
    result = {"elapsed": 0.0}
    t0 = time.perf_counter()
    try:
        yield result
    finally:
        result["elapsed"] = time.perf_counter() - t0
        if label:
            print(f"[TIMER] {label}: {result['elapsed']:.2f}s")


def now_iso():
    """Return the current UTC time as an ISO 8601 string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


# ═══════════════════════════════════════════════════════════════════════════════
# CSV Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def init_csv(filepath, header_row):
    """Create a CSV file with the given header row if it does not already exist.

    Parameters
    ----------
    filepath : str or Path
        Path to the CSV file.
    header_row : list[str]
        Column names.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    if not filepath.exists():
        with open(filepath, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header_row)


def append_csv_row(filepath, row_data):
    """Append a single row to an existing CSV file.

    Parameters
    ----------
    filepath : str or Path
        Path to the CSV file (must already exist with a header).
    row_data : list
        Values for one row, in column order.
    """
    filepath = Path(filepath)
    with open(filepath, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(row_data)


def count_csv_rows(filepath):
    """Return the number of data rows (excluding the header) in a CSV file.

    Returns 0 if the file does not exist.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        return 0
    with open(filepath, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)  # skip header
        return sum(1 for _ in reader)


# ═══════════════════════════════════════════════════════════════════════════════
# Audio I/O
# ═══════════════════════════════════════════════════════════════════════════════

def save_audio(audio_array, filepath, sample_rate=SAMPLE_RATE, label=""):
    """Save a waveform NumPy array to a WAV file at the given sample rate.

    Parameters
    ----------
    audio_array : np.ndarray
        1-D float waveform.
    filepath : str or Path
        Destination WAV path.
    sample_rate : int
        Sample rate in Hz (default 16000).
    label : str
        Optional label for the log message.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    scipy.io.wavfile.write(str(filepath), rate=sample_rate, data=audio_array)
    if label:
        print(f"[AUDIO] Saved {label} -> {filepath.name}")


def get_audio_stats(audio_array, sample_rate=SAMPLE_RATE):
    """Compute basic statistics for a waveform array.

    Returns
    -------
    dict with keys: duration_sec, rms, max_amplitude, sample_count
    """
    audio = np.asarray(audio_array, dtype=np.float64)
    sample_count = len(audio)
    duration_sec = sample_count / sample_rate
    rms = float(np.sqrt(np.mean(audio ** 2)))
    max_amplitude = float(np.max(np.abs(audio)))
    return {
        "duration_sec": round(duration_sec, 4),
        "rms": round(rms, 6),
        "max_amplitude": round(max_amplitude, 6),
        "sample_count": sample_count,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Spectrogram
# ═══════════════════════════════════════════════════════════════════════════════

def save_spectrogram_figure(audio_array, filepath, sample_rate=SAMPLE_RATE,
                            title="", n_fft=1024, hop_length=512, figsize=(10, 3)):
    """Generate and save a spectrogram PNG (linear frequency axis) for the given waveform.

    Parameters
    ----------
    audio_array : np.ndarray
        1-D float waveform.
    filepath : str or Path
        Destination PNG path.
    sample_rate : int
        Sample rate in Hz.
    title : str
        Plot title.
    n_fft : int
        FFT window size.
    hop_length : int
        Hop length between frames.
    figsize : tuple
        Figure size (width, height) in inches.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    audio = np.asarray(audio_array, dtype=np.float32)

    fig, ax = plt.subplots(figsize=figsize)
    ax.specgram(audio, Fs=sample_rate, NFFT=n_fft, noverlap=n_fft - hop_length,
                cmap="magma")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    if title:
        ax.set_title(title, fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig.savefig(str(filepath), dpi=300, bbox_inches="tight")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════════
# TeeLogger
# ═══════════════════════════════════════════════════════════════════════════════

class _TeeStream:
    """Wraps two streams so write() goes to both."""

    def __init__(self, console, logfile):
        self.console = console
        self.logfile = logfile

    def write(self, text):
        self.console.write(text)
        self.logfile.write(text)
        self.logfile.flush()

    def flush(self):
        self.console.flush()
        self.logfile.flush()


class TeeLogger:
    """Context manager that duplicates stdout/stderr to a persistent log file.

    Usage
    -----
    >>> with TeeLogger('/path/to/log.txt'):
    ...     print('This goes to console AND the log file')
    """

    def __init__(self, log_path):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = None
        self._old_stdout = None
        self._old_stderr = None

    def __enter__(self):
        self._file = open(self.log_path, "a", encoding="utf-8")
        self._old_stdout = sys.stdout
        self._old_stderr = sys.stderr
        sys.stdout = _TeeStream(self._old_stdout, self._file)
        sys.stderr = _TeeStream(self._old_stderr, self._file)
        return self

    def __exit__(self, *exc):
        sys.stdout = self._old_stdout
        sys.stderr = self._old_stderr
        if self._file:
            self._file.close()


# ═══════════════════════════════════════════════════════════════════════════════
# Checkpointing
# ═══════════════════════════════════════════════════════════════════════════════

def save_checkpoint(data, checkpoint_path=CHECKPOINT_PATH):
    """Save checkpoint data as JSON.

    Parameters
    ----------
    data : dict
        Checkpoint state to persist.
    checkpoint_path : str or Path
        Destination JSON file path.
    """
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    data["timestamp"] = now_iso()
    tmp_path = checkpoint_path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    tmp_path.replace(checkpoint_path)


def load_checkpoint(checkpoint_path=CHECKPOINT_PATH):
    """Load checkpoint data from JSON. Returns empty dict if file is missing.

    Parameters
    ----------
    checkpoint_path : str or Path
        Path to the JSON checkpoint file.

    Returns
    -------
    dict
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        return {}
    with open(checkpoint_path, "r", encoding="utf-8") as f:
        return json.load(f)


# ═══════════════════════════════════════════════════════════════════════════════
# ZIP Bundling
# ═══════════════════════════════════════════════════════════════════════════════

def bundle_results(source_dir, zip_path, extra_paths=None):
    """Create a ZIP archive of experiment results.

    Parameters
    ----------
    source_dir : str or Path
        Root directory whose contents will be added to the archive.
    zip_path : str or Path
        Destination ZIP file path.
    extra_paths : list[str or Path] or None
        Additional files to include at the archive root (e.g., log files).
    """
    source_dir = Path(source_dir)
    zip_path = Path(zip_path)
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _dirs, files in os.walk(source_dir):
            for fname in files:
                full_path = Path(root) / fname
                arcname = full_path.relative_to(source_dir.parent)
                zf.write(full_path, arcname)

        if extra_paths:
            for extra in extra_paths:
                extra = Path(extra)
                if extra.exists():
                    zf.write(extra, Path("logs") / extra.name)

    print(f"[ZIP] Bundled results -> {zip_path.name} "
          f"({zip_path.stat().st_size / 1024:.1f} KB)")


# ═══════════════════════════════════════════════════════════════════════════════
# Model Cleanup
# ═══════════════════════════════════════════════════════════════════════════════

def cleanup_model(*models):
    """Delete model objects and attempt to free GPU/MPS memory.

    Parameters
    ----------
    *models
        One or more model/pipeline objects to delete.
    """
    for model in models:
        del model
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
