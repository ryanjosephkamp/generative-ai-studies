# Author: Ryan Kamp
# Affiliation: Department of Computer Science, University of Cincinnati
# Location: Cincinnati, OH, USA
# GitHub: https://github.com/ryanjosephkamp
# Course: CS6078 Generative AI
# Assignment: Assignment 9 – Denoising and Classifier-Free Guidance with Stable Diffusion
# Date: February 26, 2026
# sd_analysis.py

"""
Analysis and visualization module for the Stable Diffusion parametric study.
Generates heatmaps, line plots, comparison grids, denoising progression strips,
and summary mosaics from experiment results.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
from PIL import Image

from utils import print_section_header, print_subsection_header


def _image_axes(ax):
    """Hide an image panel's ticks and frame but keep its axis labels visible."""
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _nearest(values, target):
    """Return the value in `values` closest to `target`."""
    return min(values, key=lambda v: abs(v - target))


# ============================================================================
# Heatmap Generation
# ============================================================================

def generate_heatmaps(metrics_df: pd.DataFrame, figures_dir: str) -> list:
    """
    Generate heatmaps showing metrics across the (steps, guidance) parameter space.

    Returns:
        List of saved figure paths.
    """
    print("  Generating heatmaps...")
    saved = []

    metrics_to_plot = [
        ("mean_pixel", "Mean Pixel Intensity", "viridis"),
        ("std_pixel", "Pixel Standard Deviation", "plasma"),
        ("saturation_pct", "Saturation Percentage (%)", "hot"),
        ("entropy", "Image Entropy (bits)", "coolwarm"),
        ("generation_time_sec", "Generation Time (seconds)", "YlOrRd"),
        ("colorfulness", "Colorfulness", "Spectral"),
        ("dynamic_range", "Dynamic Range", "inferno"),
    ]

    for metric, title, cmap in metrics_to_plot:
        if metric not in metrics_df.columns:
            continue

        try:
            pivot = metrics_df.pivot_table(
                index="num_inference_steps",
                columns="guidance_scale",
                values=metric,
                aggfunc="mean"
            )

            fig, ax = plt.subplots(figsize=(12, 8))
            im = ax.imshow(
                pivot.values,
                aspect="auto",
                origin="lower",
                cmap=cmap,
                extent=(
                    pivot.columns.min(), pivot.columns.max(),
                    pivot.index.min(), pivot.index.max()
                ),
            )
            cbar = fig.colorbar(im, ax=ax, shrink=0.8)
            cbar.set_label(title, fontsize=11)
            ax.set_xlabel("Guidance Scale", fontsize=12)
            ax.set_ylabel("Number of Inference Steps", fontsize=12)
            ax.set_title(f"{title}\nacross (num_inference_steps, guidance_scale)", fontsize=13)

            filepath = os.path.join(figures_dir, f"heatmap_{metric}.png")
            fig.savefig(filepath, dpi=150, bbox_inches="tight")
            plt.close(fig)
            saved.append(filepath)
            print(f"    Saved: heatmap_{metric}.png")

        except Exception as e:
            print(f"    Warning: Could not generate heatmap for {metric}: {e}")

    return saved


# ============================================================================
# Line Plots
# ============================================================================

def generate_line_plots(metrics_df: pd.DataFrame, figures_dir: str) -> list:
    """
    Generate line plots showing how metrics vary with steps (for select guidance)
    and with guidance (for select steps).

    Returns:
        List of saved figure paths.
    """
    print("  Generating line plots...")
    saved = []

    # Determine available guidance and step values
    all_guidance = sorted(metrics_df["guidance_scale"].unique())
    all_steps = sorted(metrics_df["num_inference_steps"].unique())

    # Select representative guidance values for line plots
    select_guidance = _select_representative_values(all_guidance, max_count=5)
    select_steps = _select_representative_values(all_steps, max_count=5)

    metrics_to_plot = [
        ("mean_pixel", "Mean Pixel Intensity"),
        ("std_pixel", "Pixel Standard Deviation"),
        ("saturation_pct", "Saturation (%)"),
        ("entropy", "Entropy (bits)"),
    ]

    # --- Metrics vs Steps (for select guidance values) ---
    for metric, label in metrics_to_plot:
        if metric not in metrics_df.columns:
            continue
        fig, ax = plt.subplots(figsize=(10, 6))
        for g in select_guidance:
            subset = metrics_df[metrics_df["guidance_scale"] == g].sort_values("num_inference_steps")
            if len(subset) > 0:
                ax.plot(subset["num_inference_steps"], subset[metric],
                        marker="o", markersize=4, label=f"guidance={g:.1f}")
        ax.set_xlabel("Number of Inference Steps", fontsize=12)
        ax.set_ylabel(label, fontsize=12)
        ax.set_title(f"{label} vs. Inference Steps", fontsize=13)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        filepath = os.path.join(figures_dir, f"line_{metric}_vs_steps.png")
        fig.savefig(filepath, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(filepath)
        print(f"    Saved: line_{metric}_vs_steps.png")

    # --- Metrics vs Guidance (for select step counts) ---
    for metric, label in metrics_to_plot:
        if metric not in metrics_df.columns:
            continue
        fig, ax = plt.subplots(figsize=(10, 6))
        for s in select_steps:
            subset = metrics_df[metrics_df["num_inference_steps"] == s].sort_values("guidance_scale")
            if len(subset) > 0:
                ax.plot(subset["guidance_scale"], subset[metric],
                        marker="s", markersize=4, label=f"steps={s}")
        ax.set_xlabel("Guidance Scale", fontsize=12)
        ax.set_ylabel(label, fontsize=12)
        ax.set_title(f"{label} vs. Guidance Scale", fontsize=13)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        filepath = os.path.join(figures_dir, f"line_{metric}_vs_guidance.png")
        fig.savefig(filepath, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(filepath)
        print(f"    Saved: line_{metric}_vs_guidance.png")

    return saved


# ============================================================================
# Assignment Comparison Grid
# ============================================================================

def generate_comparison_grid(exp_dir: str, figures_dir: str) -> list:
    """
    Generate a side-by-side comparison of the assignment-required cases:
      - (steps=30, guidance=7.5)  — baseline
      - (steps=10, guidance=7.5)  — reduced steps
      - (steps=30, guidance=0.0)  — no guidance

    Shows first, middle, last denoising step + final image for each.

    Returns:
        List of saved figure paths.
    """
    print("  Generating assignment comparison grid...")
    saved = []

    cases = [
        (30, 7.5, "Baseline\n(steps=30, g=7.5)"),
        (10, 7.5, "Reduced Steps\n(steps=10, g=7.5)"),
        (30, 0.0, "No Guidance\n(steps=30, g=0.0)"),
    ]

    step_labels = ["step_first.png", "step_middle.png", "step_last.png", "final_hq.png"]
    col_labels = ["First Step", "Middle Step", "Last Step", "Final Image"]

    images_dir = os.path.join(exp_dir, "images", "individual")

    # Guidance values present in this run (the full grid has no 7.5)
    run_guidance = sorted({
        float(name.split("_guidance_")[1])
        for name in (os.listdir(images_dir) if os.path.isdir(images_dir) else [])
        if "_guidance_" in name
    })

    # Check which cases actually exist, using the nearest guidance in the run
    existing_cases = []
    for steps, guidance, title in cases:
        if run_guidance and guidance not in run_guidance:
            guidance = _nearest(run_guidance, guidance)
            title = f"{title.split(chr(10))[0]}\n(steps={steps}, g={guidance:.1f})"
        case_dir = os.path.join(images_dir, f"steps_{steps:03d}_guidance_{guidance:05.1f}")
        if os.path.isdir(case_dir):
            existing_cases.append((steps, guidance, title, case_dir))

    if not existing_cases:
        print("    No assignment cases found — skipping comparison grid.")
        return saved

    nrows = len(existing_cases)
    ncols = len(step_labels)

    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows))
    if nrows == 1:
        axes = axes[np.newaxis, :]

    for row, (steps, guidance, title, case_dir) in enumerate(existing_cases):
        for col, fname in enumerate(step_labels):
            fpath = os.path.join(case_dir, fname)
            ax = axes[row, col]
            if os.path.exists(fpath):
                img = Image.open(fpath)
                ax.imshow(img)
            else:
                ax.text(0.5, 0.5, "N/A", ha="center", va="center", fontsize=14)
            _image_axes(ax)
            if row == 0:
                ax.set_title(col_labels[col], fontsize=11, fontweight="bold")
            if col == 0:
                ax.set_ylabel(title, fontsize=10, rotation=0, labelpad=120, va="center")

    fig.suptitle(
        "Assignment Comparison: Effect of Inference Steps and Guidance Scale",
        fontsize=14, fontweight="bold", y=1.02
    )
    fig.tight_layout()

    filepath = os.path.join(figures_dir, "assignment_comparison.png")
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(filepath)
    print(f"    Saved: assignment_comparison.png")

    return saved


# ============================================================================
# Denoising Progression Strips
# ============================================================================

def generate_progression_strips(exp_dir: str, figures_dir: str, metrics_df: pd.DataFrame) -> list:
    """
    For a selection of key cases, create horizontal strips showing the
    denoising progression (first → middle → last → final).

    Returns:
        List of saved figure paths.
    """
    print("  Generating denoising progression strips...")
    saved = []

    images_dir = os.path.join(exp_dir, "images", "individual")
    all_steps = sorted(metrics_df["num_inference_steps"].unique())
    all_guidance = sorted(metrics_df["guidance_scale"].unique())

    # Select interesting cases for progression visualization
    # Try to include: low steps, medium steps, high steps at default guidance
    target_guidance = _nearest(all_guidance, 7.5)
    target_steps = _select_representative_values(all_steps, max_count=6)

    step_files = ["step_first.png", "step_middle.png", "step_last.png", "final_hq.png"]
    col_titles = ["First", "Middle", "Last", "Final"]

    rows = []
    for s in target_steps:
        case_dir = os.path.join(images_dir, f"steps_{s:03d}_guidance_{target_guidance:05.1f}")
        if os.path.isdir(case_dir):
            rows.append((s, target_guidance, case_dir))

    if not rows:
        print("    No cases found for progression strips — skipping.")
        return saved

    nrows = len(rows)
    ncols = len(step_files)

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.5 * ncols, 3.5 * nrows))
    if nrows == 1:
        axes = axes[np.newaxis, :]

    for row, (steps, guidance, case_dir) in enumerate(rows):
        for col, fname in enumerate(step_files):
            fpath = os.path.join(case_dir, fname)
            ax = axes[row, col]
            if os.path.exists(fpath):
                img = Image.open(fpath)
                ax.imshow(img)
            else:
                ax.text(0.5, 0.5, "N/A", ha="center", va="center")
            _image_axes(ax)
            if row == 0:
                ax.set_title(col_titles[col], fontsize=11, fontweight="bold")
            if col == 0:
                ax.set_ylabel(f"steps={steps}", fontsize=10, rotation=0, labelpad=60, va="center")

    fig.suptitle(
        f"Denoising Progression (guidance_scale={target_guidance:.1f})",
        fontsize=14, fontweight="bold", y=1.02
    )
    fig.tight_layout()

    filepath = os.path.join(figures_dir, "denoising_progression.png")
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(filepath)
    print(f"    Saved: denoising_progression.png")

    return saved


# ============================================================================
# Summary Mosaic
# ============================================================================

def generate_summary_mosaic(exp_dir: str, metrics_df: pd.DataFrame, figures_dir: str) -> list:
    """
    Create a large grid of thumbnail final images across all (steps, guidance)
    combinations. Y-axis = num_inference_steps, X-axis = guidance_scale.

    Returns:
        List of saved figure paths.
    """
    print("  Generating summary mosaic...")
    saved = []

    images_dir = os.path.join(exp_dir, "images", "individual")
    all_steps = sorted(metrics_df["num_inference_steps"].unique())
    all_guidance = sorted(metrics_df["guidance_scale"].unique())

    nrows = len(all_steps)
    ncols = len(all_guidance)

    if nrows * ncols > 2000:
        print(f"    Warning: Mosaic would have {nrows * ncols} cells — using sampling.")
        # Subsample for very large grids
        all_steps = _select_representative_values(all_steps, max_count=15)
        all_guidance = _select_representative_values(all_guidance, max_count=15)
        nrows = len(all_steps)
        ncols = len(all_guidance)

    # Use a smaller thumbnail size for large mosaics
    thumb_size = max(1.0, min(3.0, 30.0 / max(nrows, ncols)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(thumb_size * ncols, thumb_size * nrows))

    if nrows == 1 and ncols == 1:
        axes = np.array([[axes]])
    elif nrows == 1:
        axes = axes[np.newaxis, :]
    elif ncols == 1:
        axes = axes[:, np.newaxis]

    for row, steps in enumerate(all_steps):
        for col, guidance in enumerate(all_guidance):
            ax = axes[row, col]
            case_dir = os.path.join(images_dir, f"steps_{steps:03d}_guidance_{guidance:05.1f}")
            fpath = os.path.join(case_dir, "final_hq.png")

            if os.path.exists(fpath):
                img = Image.open(fpath)
                ax.imshow(img)
            else:
                ax.text(0.5, 0.5, "N/A", ha="center", va="center", fontsize=6)

            _image_axes(ax)

            # Labels on edges only
            if row == nrows - 1 and ncols <= 20:
                ax.set_xlabel(f"{guidance:.0f}", fontsize=7)
            if col == 0 and nrows <= 20:
                ax.set_ylabel(f"{steps}", fontsize=7, rotation=0, labelpad=15)

    fig.suptitle(
        "Summary Mosaic: Final Images across (Steps × Guidance Scale)",
        fontsize=14, fontweight="bold"
    )
    fig.text(0.5, 0.01, "Guidance Scale →", ha="center", fontsize=12)
    fig.text(0.01, 0.5, "Inference Steps →", va="center", rotation="vertical", fontsize=12)

    fig.tight_layout(rect=(0.03, 0.03, 1, 0.97))

    filepath = os.path.join(figures_dir, "summary_mosaic.png")
    fig.savefig(filepath, dpi=100, bbox_inches="tight")
    plt.close(fig)
    saved.append(filepath)
    print(f"    Saved: summary_mosaic.png")

    return saved


# ============================================================================
# Generation Time Plot
# ============================================================================

def generate_timing_plot(metrics_df: pd.DataFrame, figures_dir: str) -> list:
    """
    Plot generation time vs. num_inference_steps.

    Returns:
        List of saved figure paths.
    """
    print("  Generating timing plot...")
    saved = []

    fig, ax = plt.subplots(figsize=(10, 6))
    time_by_steps = metrics_df.groupby("num_inference_steps")["generation_time_sec"].mean()
    ax.bar(time_by_steps.index, time_by_steps.values, color="steelblue", alpha=0.8)
    ax.set_xlabel("Number of Inference Steps", fontsize=12)
    ax.set_ylabel("Average Generation Time (seconds)", fontsize=12)
    ax.set_title("Average Generation Time vs. Inference Steps", fontsize=13)
    ax.grid(True, alpha=0.3, axis="y")

    filepath = os.path.join(figures_dir, "timing_plot.png")
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(filepath)
    print(f"    Saved: timing_plot.png")

    return saved


# ============================================================================
# Orchestrator
# ============================================================================

def run_analysis(exp_dir: str, metrics_csv_path: str) -> dict:
    """
    Run all analysis and visualization steps.

    Args:
        exp_dir: Experiment directory path.
        metrics_csv_path: Path to the metrics CSV file.

    Returns:
        Dictionary mapping figure names to file paths.
    """
    print_section_header("Running Analysis & Visualization")

    df = pd.read_csv(metrics_csv_path)
    figures_dir = os.path.join(exp_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    all_figures = {}

    # Generate all visualizations
    heatmaps = generate_heatmaps(df, figures_dir)
    all_figures["heatmaps"] = heatmaps

    lines = generate_line_plots(df, figures_dir)
    all_figures["line_plots"] = lines

    comparison = generate_comparison_grid(exp_dir, figures_dir)
    all_figures["comparison"] = comparison

    progression = generate_progression_strips(exp_dir, figures_dir, df)
    all_figures["progression"] = progression

    mosaic = generate_summary_mosaic(exp_dir, df, figures_dir)
    all_figures["mosaic"] = mosaic

    timing = generate_timing_plot(df, figures_dir)
    all_figures["timing"] = timing

    # Flatten all paths for convenience
    all_figure_paths = []
    for paths in all_figures.values():
        all_figure_paths.extend(paths)

    print()
    print(f"  Total figures generated: {len(all_figure_paths)}")
    print(f"  Figures directory: {figures_dir}")
    print()

    return all_figures


# ============================================================================
# Utility
# ============================================================================

def _select_representative_values(values: list, max_count: int = 5) -> list:
    """Select representative values from a sorted list, including endpoints."""
    if len(values) <= max_count:
        return values

    indices = np.linspace(0, len(values) - 1, max_count, dtype=int)
    return [values[i] for i in sorted(set(indices))]
