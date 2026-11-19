"""
HW12 Data Utilities — CSV logging, image saving, timing, console capture.
Used by kamp_hw12.py and hw12_experiment_runner.py.
"""

import csv
import json
import os
import sys
import time
import logging
from datetime import datetime
from pathlib import Path
from contextlib import contextmanager
from PIL import Image

# --- Project paths ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS_DIR = PROJECT_ROOT / "hw12_experiments"
PRINTOUTS_DIR = PROJECT_ROOT / "hw12_printouts"
CACHE_DIR = EXPERIMENTS_DIR / "cached_inputs"

# --- Timing context manager ---
@contextmanager
def timer(label=""):
    """Context manager that measures wall-clock time in seconds."""
    start = time.perf_counter()
    result = {"elapsed_sec": 0.0}
    try:
        yield result
    finally:
        result["elapsed_sec"] = round(time.perf_counter() - start, 3)
        if label:
            print(f"[TIMER] {label}: {result['elapsed_sec']:.3f}s")

# --- CSV utilities ---
def init_csv(filepath, header_row):
    """Create a CSV file with header if it doesn't exist."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    if not filepath.exists():
        with open(filepath, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header_row)
        print(f"[CSV] Initialized: {filepath}")
    return filepath

def append_csv_row(filepath, row_data):
    """Append a single row to an existing CSV file."""
    with open(filepath, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(row_data)

def count_csv_rows(filepath):
    """Count data rows (excluding header) in a CSV file."""
    with open(filepath, "r", encoding="utf-8") as f:
        return sum(1 for _ in f) - 1  # subtract header

# --- Image saving ---
def save_image(image, filepath, label=""):
    """Save a PIL Image to the specified path."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    image.save(filepath)
    size_kb = filepath.stat().st_size / 1024
    if label:
        print(f"[IMG] {label}: {filepath.name} ({size_kb:.1f} KB)")
    return filepath

def load_cached_image(name):
    """Load a cached input image by name."""
    path = CACHE_DIR / f"{name}.png"
    if not path.exists():
        raise FileNotFoundError(f"Cached image not found: {path}")
    return Image.open(path).convert("RGB")

# --- Console capture ---
class TeeLogger:
    """Duplicates stdout/stderr to both console and a log file."""

    def __init__(self, log_path):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_file = open(self.log_path, "a", encoding="utf-8")
        self.stdout = sys.stdout
        self.stderr = sys.stderr

    def start(self):
        sys.stdout = self
        sys.stderr = self
        self._write_header()
        return self

    def _write_header(self):
        header = f"\n{'='*60}\n[SESSION START] {datetime.now().isoformat()}\n{'='*60}\n"
        self.log_file.write(header)
        self.log_file.flush()

    def write(self, data):
        self.stdout.write(data)
        self.log_file.write(data)
        self.log_file.flush()

    def flush(self):
        self.stdout.flush()
        self.log_file.flush()

    def stop(self):
        footer = f"\n{'='*60}\n[SESSION END] {datetime.now().isoformat()}\n{'='*60}\n"
        self.log_file.write(footer)
        self.log_file.flush()
        sys.stdout = self.stdout
        sys.stderr = self.stderr
        self.log_file.close()

# --- Checkpointing ---
CHECKPOINT_PATH = EXPERIMENTS_DIR / "checkpoint.json"

def save_checkpoint(data):
    """Save checkpoint data to JSON."""
    data["timestamp"] = datetime.now().isoformat()
    with open(CHECKPOINT_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"[CHECKPOINT] Saved: {data.get('last_completed_step', 'unknown')}")

def load_checkpoint():
    """Load checkpoint data, or return None if no checkpoint exists."""
    if CHECKPOINT_PATH.exists():
        with open(CHECKPOINT_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"[CHECKPOINT] Loaded: last completed = {data.get('last_completed_step', 'unknown')}")
        return data
    return None

# --- Timestamp utility ---
def now_iso():
    """Return current time in ISO 8601 format."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# --- VRAM cleanup ---
def cleanup_pipeline(pipeline, pipeline_name=""):
    """Delete a pipeline and clear CUDA cache."""
    import torch
    del pipeline
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    if pipeline_name:
        print(f"[VRAM] Unloaded: {pipeline_name}")
