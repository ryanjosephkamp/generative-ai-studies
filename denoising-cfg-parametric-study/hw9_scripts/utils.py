# Author: Ryan Kamp
# Affiliation: Department of Computer Science, University of Cincinnati
# Location: Cincinnati, OH, USA
# GitHub: https://github.com/ryanjosephkamp
# Course: CS6078 Generative AI
# Assignment: Assignment 9 – Denoising and Classifier-Free Guidance with Stable Diffusion
# Date: February 26, 2026
# utils.py

"""
Utility functions for logging, image display/saving, and experiment directory setup.
"""

import os
import sys
import datetime
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving figures
import matplotlib.pyplot as plt


# ============================================================================
# TeeLogger — Dual-output logger (console + file)
# ============================================================================

class TeeLogger:
    """
    Redirects sys.stdout so that all print() output is simultaneously
    written to the console and to a log file (Markdown format).
    """

    def __init__(self, filepath: str):
        self.filepath = filepath
        self.log_file = open(filepath, "w", encoding="utf-8")
        self.original_stdout = sys.stdout
        sys.stdout = self

    def write(self, message: str):
        """Write to both console and log file."""
        self.original_stdout.write(message)
        self.log_file.write(message)

    def flush(self):
        """Flush both outputs."""
        self.original_stdout.flush()
        self.log_file.flush()

    def isatty(self):
        """Return whether the original stdout is a TTY."""
        return hasattr(self.original_stdout, 'isatty') and self.original_stdout.isatty()

    def fileno(self):
        """Return the file descriptor of the original stdout."""
        return self.original_stdout.fileno()

    @property
    def encoding(self):
        """Return the encoding of the original stdout."""
        return getattr(self.original_stdout, 'encoding', 'utf-8')

    def close(self):
        """Restore original stdout and close the log file."""
        sys.stdout = self.original_stdout
        self.log_file.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


# ============================================================================
# Directory Setup
# ============================================================================

def setup_experiment_dir(base_dir: str) -> str:
    """
    Create a timestamped experiment directory with all required subdirectories.

    Structure:
        exp_YYYYMMDD_HHMMSS/
        ├── figures/              # Analysis figures (heatmaps, plots, mosaics)
        ├── images/
        │   └── individual/       # Per-case images (step_first, step_middle, etc.)
        ├── data/
        │   └── metrics.csv       # Experiment metrics CSV
        ├── experiment_report.md  # Detailed experiment markdown report
        ├── console_printout.md   # Full console output log
        └── experiment_config.json

    Args:
        base_dir: Base directory (e.g., 'hw9_experiments')

    Returns:
        Absolute path to the experiment directory.
    """
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = os.path.join(base_dir, f"exp_{timestamp}")

    subdirs = [
        os.path.join(exp_dir, "figures"),
        os.path.join(exp_dir, "images", "individual"),
        os.path.join(exp_dir, "data"),
    ]

    for d in subdirs:
        os.makedirs(d, exist_ok=True)

    return exp_dir


# ============================================================================
# Image Utilities
# ============================================================================

def tensor_to_numpy(image_tensor):
    """
    Convert a torch image tensor (C, H, W) in [0, 1] range to a numpy array (H, W, C).
    Handles both GPU and CPU tensors.
    """
    import torch
    if isinstance(image_tensor, torch.Tensor):
        img = image_tensor.detach().cpu().float().clamp(0, 1)
        img_np = img.permute(1, 2, 0).numpy()
    else:
        img_np = np.array(image_tensor)
    return img_np


def show_image(image_tensor, title=None):
    """
    Display an image from a torch tensor (C, H, W) in [0, 1] range.
    Custom replacement for genaibook.core.show_image.
    """
    img_np = tensor_to_numpy(image_tensor)
    plt.imshow(img_np)
    if title:
        plt.title(title, fontsize=10)
    plt.axis("off")


def save_image(image_tensor, filepath: str, title=None, dpi: int = 150):
    """
    Save an image tensor (C, H, W) to a file without displaying.
    """
    fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    img_np = tensor_to_numpy(image_tensor)
    ax.imshow(img_np)
    if title:
        ax.set_title(title, fontsize=10)
    ax.axis("off")
    fig.savefig(filepath, dpi=dpi, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def save_image_pil(image_tensor, filepath: str):
    """
    Save an image tensor (C, H, W) to a file using PIL for maximum quality.
    """
    from PIL import Image
    img_np = tensor_to_numpy(image_tensor)
    img_uint8 = (img_np * 255).astype(np.uint8)
    Image.fromarray(img_uint8).save(filepath)


# ============================================================================
# Console Formatting
# ============================================================================

def print_section_header(title: str, char: str = "=", width: int = 70):
    """Print a formatted section header."""
    print(f"\n{char * width}")
    print(f"  {title}")
    print(f"{char * width}\n")


def print_subsection_header(title: str, char: str = "-", width: int = 50):
    """Print a formatted subsection header."""
    print(f"\n{char * width}")
    print(f"  {title}")
    print(f"{char * width}\n")


def format_time(seconds: float) -> str:
    """Format seconds into a human-readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        mins = int(seconds // 60)
        secs = seconds % 60
        return f"{mins}m {secs:.1f}s"
    else:
        hrs = int(seconds // 3600)
        mins = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hrs}h {mins}m {secs:.1f}s"


def get_device_info() -> dict:
    """Get information about the compute device."""
    import torch
    info = {
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": "cpu",
        "gpu_name": "N/A",
        "gpu_memory": "N/A",
    }
    if torch.cuda.is_available():
        info["device"] = "cuda"
        info["gpu_name"] = torch.cuda.get_device_name(0)
        mem = torch.cuda.get_device_properties(0).total_memory
        info["gpu_memory"] = f"{mem / 1e9:.1f} GB"
    return info
