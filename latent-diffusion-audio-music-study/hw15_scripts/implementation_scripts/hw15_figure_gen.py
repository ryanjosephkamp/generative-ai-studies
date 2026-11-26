#!/usr/bin/env python3
"""
HW15 figure generation.

Reads the experiment CSVs in hw15_experiments/ and writes the report figures
to hw15_reports/figures/ (line and bar charts at 300 dpi, spectrogram panels
at 150 dpi), plus figure_map.csv, which lists each figure and what it plots.

Figures that need audio (the spectrogram panels and the Exp 6 same-seed
distance chart) read WAVs from --audio-root, a folder with the
hw15_experiments layout (<group>/<experiment>/audio/<clip>.wav); they are
skipped when the clips are not there. The WAVs are not in the repository.

When the pipelines' rows come from runs on different dates (MusicLDM was
rerun), legend labels carry each pipeline's run date; generation times from
different runs were measured on different GPUs.

Usage:
    python hw15_figure_gen.py [--audio-root DIR]
"""

from pathlib import Path
import argparse
import csv
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import scipy.io.wavfile

# ── Paths ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = PROJECT_ROOT / "hw15_experiments"
GROUP_A = EXP_ROOT / "group_a_audio_diffusion"
GROUP_B = EXP_ROOT / "group_b_duration_seed_cross"
REPORT_FIGS = PROJECT_ROOT / "hw15_reports" / "figures"
FIG_DIR = REPORT_FIGS
AUDIO_ROOT = EXP_ROOT  # set from --audio-root in main()

SAMPLE_RATE = 16000

# ── Pipeline display names and colors ──────────────────────────────────────
PIPELINE_DISPLAY = {
    "audioldm2": "AudioLDM 2",
    "audioldm": "AudioLDM",
    "musicldm": "MusicLDM",
}
PIPELINE_COLORS = {
    "audioldm2": "#2f6fed",
    "audioldm": "#e74c3c",
    "musicldm": "#2ecc71",
}
PIPELINE_ORDER = ["audioldm2", "audioldm", "musicldm"]
PIPELINE_LABEL = dict(PIPELINE_DISPLAY)  # display name, plus run date when runs differ (set in main)
PANEL_DPI = 150


# ── Helpers ────────────────────────────────────────────────────────────────

def read_csv(path):
    """Read a CSV file and return a list of dicts."""
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def to_float(val, default=0.0):
    try:
        return float(val)
    except (ValueError, TypeError):
        return default


def audio_folder(exp_dir):
    """Folder holding an experiment's WAVs under AUDIO_ROOT."""
    return AUDIO_ROOT / exp_dir.relative_to(EXP_ROOT) / "audio"


def set_pipeline_labels():
    """Add each pipeline's run date to its label when the rows come from runs on different dates."""
    dates = {}
    for csv_path in sorted(EXP_ROOT.glob("group_*/*/*.csv")):
        for row in read_csv(csv_path):
            dates.setdefault(row["pipeline"], set()).add((row.get("timestamp") or "")[:10])
    if len({frozenset(v) for v in dates.values()}) > 1:
        for p, ds in dates.items():
            when = ", ".join(f"{date.fromisoformat(d):%b} {date.fromisoformat(d).day}, {date.fromisoformat(d).year}"
                             for d in sorted(ds) if d)
            PIPELINE_LABEL[p] = f"{PIPELINE_DISPLAY[p]} (run {when})"


def remap_audio_path(csv_audio_path, exp_dir):
    """Find a row's WAV under AUDIO_ROOT by its file name."""
    filename = Path(csv_audio_path).name
    local_path = audio_folder(exp_dir) / filename
    if local_path.exists():
        return local_path
    return None


def load_audio(audio_path):
    """Load a WAV file and return float32 array."""
    rate, audio = scipy.io.wavfile.read(audio_path)
    if audio.dtype == np.int16:
        audio = audio.astype(np.float32) / 32768.0
    elif audio.dtype == np.int32:
        audio = audio.astype(np.float32) / 2147483648.0
    elif audio.dtype != np.float32:
        audio = audio.astype(np.float32)
    return rate, audio


def grouped_stats(rows, x_col, y_col, group_col):
    """Compute mean and std of y_col grouped by (group_col, x_col)."""
    data = {}
    for row in rows:
        grp = row[group_col]
        x = to_float(row[x_col])
        y = to_float(row[y_col])
        data.setdefault(grp, {}).setdefault(x, []).append(y)

    result = {}
    for grp, xvals in data.items():
        xs = sorted(xvals.keys())
        means = [np.mean(xvals[x]) for x in xs]
        stds = [np.std(xvals[x]) for x in xs]
        result[grp] = (xs, means, stds)
    return result


# ── Sweep Line Plots ──────────────────────────────────────────────────────

def create_sweep_line_plot(rows, x_col, y_col, group_col, title, xlabel, ylabel, save_path):
    """Create a line plot with error bands for a parameter sweep."""
    stats = grouped_stats(rows, x_col, y_col, group_col)
    fig, ax = plt.subplots(figsize=(9, 5))

    for pipeline in PIPELINE_ORDER:
        if pipeline not in stats:
            continue
        xs, means, stds = stats[pipeline]
        color = PIPELINE_COLORS[pipeline]
        label = PIPELINE_LABEL[pipeline]
        ax.plot(xs, means, marker="o", label=label, linewidth=2, color=color)
        ax.fill_between(xs,
                        [m - s for m, s in zip(means, stds)],
                        [m + s for m, s in zip(means, stds)],
                        alpha=0.15, color=color)

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.legend(fontsize=10, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path.name}")


# ── Spectrogram Panels ────────────────────────────────────────────────────

def create_spectrogram_panel(audio_paths, labels, title, save_path, figsize_per_row=2.8):
    """Create a multi-panel spectrogram figure from audio files."""
    n = len(audio_paths)
    fig, axes = plt.subplots(n, 1, figsize=(10, figsize_per_row * n), squeeze=False)
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)

    for idx, (audio_path, label) in enumerate(zip(audio_paths, labels)):
        rate, audio = load_audio(audio_path)
        axes[idx][0].specgram(audio, Fs=rate, NFFT=1024, noverlap=512, cmap="magma")
        axes[idx][0].set_ylabel(label, fontsize=9)
        if idx == n - 1:
            axes[idx][0].set_xlabel("Time (s)")

    plt.tight_layout()
    fig.savefig(save_path, dpi=PANEL_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path.name}")


# ── Bar Charts ─────────────────────────────────────────────────────────────

def create_grouped_bar_chart(categories, groups, values, title, xlabel, ylabel, save_path,
                             group_labels=None, legend_title=None):
    """Create a grouped bar chart.

    Parameters
    ----------
    categories : list[str]
        X-axis categories (e.g., pipeline names).
    groups : list[str]
        Group labels within each category.
    values : dict[str, list[float]]
        {group_name: [value_per_category]}.
    """
    x = np.arange(len(categories))
    n_groups = len(groups)
    width = 0.7 / max(n_groups, 1)

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, group in enumerate(groups):
        offset = (i - n_groups / 2 + 0.5) * width
        label = group_labels.get(group, group) if group_labels else group
        bars = ax.bar(x + offset, values[group], width, label=label, edgecolor="black", linewidth=0.5)
        for bar, val in zip(bars, values[group]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{val:.0f}" if abs(val) >= 10 else f"{val:.3f}", ha="center", va="bottom", fontsize=7)

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.legend(fontsize=9, title=legend_title, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path.name}")


def create_simple_bar_chart(labels, values, title, ylabel, save_path, colors=None):
    """Create a simple bar chart."""
    fig, ax = plt.subplots(figsize=(8, 5))
    if colors is None:
        colors = [PIPELINE_COLORS.get(l, "#999999") for l in labels]
    display_labels = [PIPELINE_LABEL.get(l, l) for l in labels]
    bars = ax.bar(display_labels, values, color=colors, edgecolor="black", linewidth=0.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{val:.4f}", ha="center", va="bottom", fontsize=9)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path.name}")


# ── Heatmap ────────────────────────────────────────────────────────────────

def create_heatmap(matrix, row_labels, col_labels, title, save_path, fmt=".1f"):
    """Create an annotated heatmap figure."""
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=9, rotation=30, ha="right")
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=9)

    for i in range(len(row_labels)):
        for j in range(len(col_labels)):
            ax.text(j, i, f"{matrix[i, j]:{fmt}}", ha="center", va="center", fontsize=8)

    ax.set_title(title, fontsize=13, fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path.name}")


# ── Table Figure ───────────────────────────────────────────────────────────

def create_table_figure(col_headers, row_data, title, save_path):
    """Render a table as a matplotlib figure."""
    fig, ax = plt.subplots(figsize=(10, 3 + 0.45 * len(row_data)))
    ax.axis("off")
    table = ax.table(cellText=row_data, colLabels=col_headers, loc="center",
                     cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.1, 1.3)
    # Style header row
    for j in range(len(col_headers)):
        table[0, j].set_facecolor("#4472C4")
        table[0, j].set_text_props(color="white", fontweight="bold")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path.name}")


# ══════════════════════════════════════════════════════════════════════════
# EXPERIMENT-SPECIFIC FIGURE GENERATORS
# ══════════════════════════════════════════════════════════════════════════

def gen_exp1_figures():
    """Figure 1: Baseline spectrogram panel."""
    print("\n[Exp 1] Generating baseline spectrogram panel...")
    exp_dir = GROUP_A / "exp1_baselines"
    audio_dir = audio_folder(exp_dir)

    audio_files = [
        audio_dir / "ga22b_exp1_baseline.wav",
        audio_dir / "ga22c_exp1_baseline.wav",
        audio_dir / "ga22d_exp1_baseline.wav",
    ]
    labels = ["AudioLDM 2 (100 steps, 10.0s)", "AudioLDM (100 steps, 5.0s)", "MusicLDM (10 steps, 5.0s)"]

    existing = [(a, l) for a, l in zip(audio_files, labels) if a.exists()]
    if not existing:
        print("  WARNING: No baseline audio files found, skipping.")
        return

    paths, lbls = zip(*existing)
    save_path = FIG_DIR / "exp1_baseline_spectrograms.png"
    create_spectrogram_panel(list(paths), list(lbls),
                             "Experiment 1: Baseline Spectrograms", save_path)


def gen_exp2_figures():
    """Figures 2-6: Step count sweep."""
    print("\n[Exp 2] Generating step count sweep figures...")
    exp_dir = GROUP_A / "exp2_step_count"
    csv_path = exp_dir / "exp2_step_count.csv"
    rows = read_csv(csv_path)

    # Fig 2: Spectral centroid vs step count
    create_sweep_line_plot(
        rows, "num_inference_steps", "spectral_centroid_hz", "pipeline",
        "Exp 2: Spectral Centroid vs. Denoising Step Count",
        "Number of Inference Steps", "Spectral Centroid (Hz)",
        FIG_DIR / "exp2_step_count_spectral_centroid.png")

    # Fig 3: RMS vs step count
    create_sweep_line_plot(
        rows, "num_inference_steps", "waveform_rms", "pipeline",
        "Exp 2: Waveform RMS vs. Denoising Step Count",
        "Number of Inference Steps", "Waveform RMS (full scale = 1)",
        FIG_DIR / "exp2_step_count_rms.png")

    # Fig 4: Runtime vs step count
    create_sweep_line_plot(
        rows, "num_inference_steps", "generation_time_sec", "pipeline",
        "Exp 2: Generation Time vs. Denoising Step Count",
        "Number of Inference Steps", "Generation Time (s)",
        FIG_DIR / "exp2_step_count_runtime.png")

    # Fig 5: Spectrogram panel — one sample per pipeline at selected step counts
    step_targets = [10, 50, 200]
    audio_paths = []
    labels = []
    for steps in step_targets:
        for pipeline in PIPELINE_ORDER:
            prefix = {"audioldm2": "ga22b", "audioldm": "ga22c", "musicldm": "ga22d"}[pipeline]
            fname = f"{prefix}_exp2_steps{steps}_seed42.wav"
            fpath = audio_folder(exp_dir) / fname
            if fpath.exists():
                audio_paths.append(fpath)
                labels.append(f"{PIPELINE_LABEL[pipeline]} — {steps} steps")

    if audio_paths:
        create_spectrogram_panel(
            audio_paths, labels,
            "Exp 2: Spectrograms Across Step Counts (seed=42)",
            FIG_DIR / "exp2_step_count_spectrogram_panel.png",
            figsize_per_row=2.2)

    # Fig 6: Cross-seed variance at each step count
    # Compute std of spectral centroid across seeds for each (pipeline, steps)
    variance_data = {}
    for row in rows:
        key = (row["pipeline"], to_float(row["num_inference_steps"]))
        variance_data.setdefault(key, []).append(to_float(row["spectral_centroid_hz"]))

    fig, ax = plt.subplots(figsize=(9, 5))
    for pipeline in PIPELINE_ORDER:
        steps_list = sorted(set(to_float(r["num_inference_steps"]) for r in rows if r["pipeline"] == pipeline))
        stds = []
        for s in steps_list:
            vals = variance_data.get((pipeline, s), [])
            stds.append(np.std(vals) if len(vals) > 1 else 0.0)
        ax.plot(steps_list, stds, marker="s", label=PIPELINE_LABEL[pipeline],
                color=PIPELINE_COLORS[pipeline], linewidth=2)

    ax.set_title("Exp 2: Cross-Seed Spectral Centroid Variance vs. Step Count",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Number of Inference Steps", fontsize=11)
    ax.set_ylabel("Std Dev of Spectral Centroid (Hz)", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "exp2_step_count_seed_variance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: exp2_step_count_seed_variance.png")


def gen_exp3_figures():
    """Figures 7-10: Guidance scale sensitivity."""
    print("\n[Exp 3] Generating guidance scale figures...")
    exp_dir = GROUP_A / "exp3_guidance_scale"
    csv_path = exp_dir / "exp3_guidance_scale.csv"
    rows = read_csv(csv_path)

    # Fig 7: Spectral centroid vs guidance scale
    create_sweep_line_plot(
        rows, "guidance_scale", "spectral_centroid_hz", "pipeline",
        "Exp 3: Spectral Centroid vs. Guidance Scale",
        "Guidance Scale (1.0 = guidance off)", "Spectral Centroid (Hz)",
        FIG_DIR / "exp3_guidance_spectral_centroid.png")

    # Fig 8: RMS vs guidance scale
    create_sweep_line_plot(
        rows, "guidance_scale", "waveform_rms", "pipeline",
        "Exp 3: Waveform RMS vs. Guidance Scale",
        "Guidance Scale (1.0 = guidance off)", "Waveform RMS (full scale = 1)",
        FIG_DIR / "exp3_guidance_rms.png")

    # Fig 9: Spectrogram panel — guidance scale examples
    guidance_targets = [1.0, 3.5, 7.5]
    audio_paths = []
    labels = []
    for gs in guidance_targets:
        gs_str = f"{gs:.1f}".replace(".", "p")
        for pipeline in PIPELINE_ORDER:
            prefix = {"audioldm2": "ga22b", "audioldm": "ga22c", "musicldm": "ga22d"}[pipeline]
            fname = f"{prefix}_exp3_guidance{gs_str}_seed42.wav"
            fpath = audio_folder(exp_dir) / fname
            if fpath.exists():
                audio_paths.append(fpath)
                labels.append(f"{PIPELINE_LABEL[pipeline]} — gs={gs}")

    if audio_paths:
        create_spectrogram_panel(
            audio_paths, labels,
            "Exp 3: Spectrograms Across Guidance Scales (seed=42)",
            FIG_DIR / "exp3_guidance_spectrogram_panel.png",
            figsize_per_row=2.2)

    # Fig 10: Runtime vs guidance scale
    create_sweep_line_plot(
        rows, "guidance_scale", "generation_time_sec", "pipeline",
        "Exp 3: Generation Time vs. Guidance Scale",
        "Guidance Scale (1.0 = guidance off)", "Generation Time (s)",
        FIG_DIR / "exp3_guidance_runtime.png")


def gen_exp4_figures():
    """Figures 11-14: Prompt variation."""
    print("\n[Exp 4] Generating prompt variation figures...")
    exp_dir = GROUP_A / "exp4_prompt_variation"
    csv_path = exp_dir / "exp4_prompt_variation.csv"
    rows = read_csv(csv_path)

    # Prompts from shortest to longest, with readable labels for the legend
    prompt_order = ["simple_music", "ambient_synth", "rock_guitar", "techno_baseline", "jazz_piano"]
    prompt_labels = {"simple_music": "Music", "ambient_synth": "Ambient synth", "rock_guitar": "Rock guitar",
                     "techno_baseline": "Techno", "jazz_piano": "Jazz piano"}
    present = set(r["prompt_tag"] for r in rows)
    prompt_tags = [t for t in prompt_order if t in present] + sorted(present - set(prompt_order))

    # Fig 11: Spectral centroid by prompt and pipeline (grouped bar chart)
    categories = [PIPELINE_LABEL.get(p, p) for p in PIPELINE_ORDER]
    values = {}
    for pt in prompt_tags:
        vals = []
        for pipeline in PIPELINE_ORDER:
            matching = [to_float(r["spectral_centroid_hz"]) for r in rows
                        if r["pipeline"] == pipeline and r["prompt_tag"] == pt]
            vals.append(np.mean(matching) if matching else 0.0)
        values[pt] = vals

    create_grouped_bar_chart(
        categories, prompt_tags, values,
        "Exp 4: Spectral Centroid by Prompt and Pipeline",
        "Pipeline", "Mean Spectral Centroid (Hz)",
        FIG_DIR / "exp4_prompt_spectral_centroid.png",
        group_labels=prompt_labels, legend_title="Prompt")

    # Fig 12: Spectrogram panel — minimal vs complex prompt per pipeline
    # Use simple_music (Minimal) and ambient_synth (Medium complexity)
    audio_paths = []
    labels = []
    for prompt_tag in ["simple_music", "ambient_synth"]:
        for pipeline in PIPELINE_ORDER:
            prefix = {"audioldm2": "ga22b", "audioldm": "ga22c", "musicldm": "ga22d"}[pipeline]
            fname = f"{prefix}_exp4_{prompt_tag}_seed42.wav"
            fpath = audio_folder(exp_dir) / fname
            if fpath.exists():
                audio_paths.append(fpath)
                complexity = "Minimal" if prompt_tag == "simple_music" else "Medium"
                labels.append(f"{PIPELINE_LABEL[pipeline]} — {prompt_tag} ({complexity})")

    if audio_paths:
        create_spectrogram_panel(
            audio_paths, labels,
            "Exp 4: Minimal vs. Complex Prompts (seed=42)",
            FIG_DIR / "exp4_prompt_spectrogram_panel.png",
            figsize_per_row=2.2)

    # Fig 13: Prompt sensitivity heatmap — spectral distance between prompts per pipeline
    # For each pipeline, compute pairwise spectral centroid mean differences between prompts
    pipeline_prompt_centroids = {}
    for pipeline in PIPELINE_ORDER:
        for pt in prompt_tags:
            matching = [to_float(r["spectral_centroid_hz"]) for r in rows
                        if r["pipeline"] == pipeline and r["prompt_tag"] == pt]
            pipeline_prompt_centroids[(pipeline, pt)] = np.mean(matching) if matching else 0.0

    # Create per-pipeline heatmap of centroid range to show prompt sensitivity
    matrix = np.zeros((len(PIPELINE_ORDER), len(prompt_tags)))
    for i, pipeline in enumerate(PIPELINE_ORDER):
        global_mean = np.mean([pipeline_prompt_centroids[(pipeline, pt)] for pt in prompt_tags])
        for j, pt in enumerate(prompt_tags):
            matrix[i, j] = abs(pipeline_prompt_centroids[(pipeline, pt)] - global_mean)

    create_heatmap(
        matrix,
        [PIPELINE_LABEL[p] for p in PIPELINE_ORDER],
        prompt_tags,
        "Exp 4: Spectral Centroid Deviation from Pipeline Mean per Prompt",
        FIG_DIR / "exp4_prompt_sensitivity_heatmap.png")

    # Fig 14: RMS by prompt and pipeline
    rms_values = {}
    for pt in prompt_tags:
        vals = []
        for pipeline in PIPELINE_ORDER:
            matching = [to_float(r["waveform_rms"]) for r in rows
                        if r["pipeline"] == pipeline and r["prompt_tag"] == pt]
            vals.append(np.mean(matching) if matching else 0.0)
        rms_values[pt] = vals

    create_grouped_bar_chart(
        categories, prompt_tags, rms_values,
        "Exp 4: Waveform RMS by Prompt and Pipeline",
        "Pipeline", "Mean Waveform RMS (full scale = 1)",
        FIG_DIR / "exp4_prompt_rms_comparison.png")


def gen_exp5_figures():
    """Figures 15-18: Audio duration."""
    print("\n[Exp 5] Generating duration sweep figures...")
    exp_dir = GROUP_B / "exp5_duration"
    csv_path = exp_dir / "exp5_duration.csv"
    rows = read_csv(csv_path)

    # Fig 15: Spectral centroid vs duration
    create_sweep_line_plot(
        rows, "audio_length_in_s", "spectral_centroid_hz", "pipeline",
        "Exp 5: Spectral Centroid vs. Requested Duration",
        "Requested Audio Duration (s)", "Spectral Centroid (Hz)",
        FIG_DIR / "exp5_duration_spectral_centroid.png")

    # Fig 16: Runtime vs duration
    create_sweep_line_plot(
        rows, "audio_length_in_s", "generation_time_sec", "pipeline",
        "Exp 5: Generation Time vs. Requested Duration",
        "Requested Audio Duration (s)", "Generation Time (s)",
        FIG_DIR / "exp5_duration_runtime.png")

    # Fig 17: Spectrogram panel — durations for seed=42
    dur_targets = [2.5, 5.0, 10.0, 20.0]
    audio_paths = []
    labels = []
    for dur in dur_targets:
        dur_str = f"{dur:.1f}".replace(".", "p")
        for pipeline in PIPELINE_ORDER:
            prefix = {"audioldm2": "ga22b", "audioldm": "ga22c", "musicldm": "ga22d"}[pipeline]
            fname = f"{prefix}_exp5_dur{dur_str}_seed42.wav"
            fpath = audio_folder(exp_dir) / fname
            if fpath.exists():
                audio_paths.append(fpath)
                labels.append(f"{PIPELINE_LABEL[pipeline]} — {dur}s")

    if audio_paths:
        create_spectrogram_panel(
            audio_paths, labels,
            "Exp 5: Spectrograms Across Durations (seed=42)",
            FIG_DIR / "exp5_duration_spectrogram_panel.png",
            figsize_per_row=2.0)

    # Fig 18: Actual vs requested duration ratio
    create_sweep_line_plot(
        rows, "audio_length_in_s", "actual_vs_requested_duration_ratio", "pipeline",
        "Exp 5: Actual/Requested Duration Ratio vs. Requested Duration",
        "Requested Audio Duration (s)", "Actual ÷ Requested Duration",
        FIG_DIR / "exp5_duration_actual_vs_requested.png")


def gen_exp6_figures():
    """Figures 19-21: Seed reproducibility."""
    print("\n[Exp 6] Generating seed reproducibility figures...")
    exp_dir = GROUP_B / "exp6_seed_reproducibility"
    csv_path = exp_dir / "exp6_seed_reproducibility.csv"
    rows = read_csv(csv_path)

    # Build pairs: same pipeline + same seed, different runs
    pairs = {}  # (pipeline, seed) -> {run_index: row}
    for row in rows:
        key = (row["pipeline"], row["seed"])
        run_idx = row["run_index"]
        pairs.setdefault(key, {})[run_idx] = row

    # Fig 19: Same-seed L2 distance by pipeline
    # Compute L2 distance between run1 and run2 audio for same seed
    l2_by_pipeline = {p: [] for p in PIPELINE_ORDER}
    for (pipeline, seed), runs in pairs.items():
        if "1" in runs and "2" in runs:
            path1 = remap_audio_path(runs["1"]["output_audio_path"], exp_dir)
            path2 = remap_audio_path(runs["2"]["output_audio_path"], exp_dir)
            if path1 and path2:
                _, a1 = load_audio(path1)
                _, a2 = load_audio(path2)
                max_len = max(len(a1), len(a2))
                if len(a1) < max_len:
                    a1 = np.pad(a1, (0, max_len - len(a1)))
                if len(a2) < max_len:
                    a2 = np.pad(a2, (0, max_len - len(a2)))
                l2 = float(np.sqrt(np.mean((a1 - a2) ** 2)))
                l2_by_pipeline[pipeline].append(l2)

    pipeline_l2_means = []
    pipeline_labels = []
    for p in PIPELINE_ORDER:
        vals = l2_by_pipeline[p]
        pipeline_labels.append(p)
        pipeline_l2_means.append(np.mean(vals) if vals else 0.0)

    if all(l2_by_pipeline[p] for p in PIPELINE_ORDER):
        create_simple_bar_chart(
            pipeline_labels, pipeline_l2_means,
            "Exp 6: Same-Seed L2 Distance by Pipeline",
            "Mean L2 Distance (RMS of Differences)",
            FIG_DIR / "exp6_seed_reproducibility_l2.png")
    else:
        print("  Skipped exp6_seed_reproducibility_l2.png: Exp 6 WAVs not found under --audio-root")

    # Fig 20: Cross-seed spectral variation by pipeline
    # Compute std of spectral centroid across different seeds (using run1)
    centroid_by_pipeline = {p: [] for p in PIPELINE_ORDER}
    for row in rows:
        if row["run_index"] == "1":
            centroid_by_pipeline[row["pipeline"]].append(to_float(row["spectral_centroid_hz"]))

    cross_seed_std = []
    cross_labels = []
    for p in PIPELINE_ORDER:
        vals = centroid_by_pipeline[p]
        cross_labels.append(p)
        cross_seed_std.append(np.std(vals) if len(vals) > 1 else 0.0)

    create_simple_bar_chart(
        cross_labels, cross_seed_std,
        "Exp 6: Cross-Seed Spectral Centroid Variation",
        "Std Dev of Spectral Centroid (Hz)",
        FIG_DIR / "exp6_cross_seed_variation.png")

    # Fig 21: Spectrogram panel — same seed, two runs per pipeline
    audio_paths = []
    labels = []
    for pipeline in PIPELINE_ORDER:
        prefix = {"audioldm2": "ga22b", "audioldm": "ga22c", "musicldm": "ga22d"}[pipeline]
        for run_idx in ["1", "2"]:
            fname = f"{prefix}_exp6_seed42_run{run_idx}.wav"
            fpath = audio_folder(exp_dir) / fname
            if fpath.exists():
                audio_paths.append(fpath)
                labels.append(f"{PIPELINE_LABEL[pipeline]} — seed=42, run {run_idx}")

    if audio_paths:
        create_spectrogram_panel(
            audio_paths, labels,
            "Exp 6: Same-Seed Reproducibility (seed=42, Two Runs)",
            FIG_DIR / "exp6_seed_spectrogram_panel.png",
            figsize_per_row=2.2)


def gen_exp7_figures():
    """Figures 22-25: Cross-pipeline synthesis."""
    print("\n[Exp 7] Generating cross-pipeline figures...")
    exp_dir = GROUP_B / "exp7_cross_pipeline"
    csv_path = exp_dir / "exp7_cross_pipeline.csv"
    rows = read_csv(csv_path)

    prompt_tags = sorted(set(r["prompt_tag"] for r in rows))

    # Fig 22: Spectral centroid by pipeline at the Exp 7 settings (steps and
    # guidance with the highest mean RMS in Exp 2 and Exp 3)
    categories = prompt_tags
    values = {}
    for pipeline in PIPELINE_ORDER:
        vals = []
        for pt in prompt_tags:
            matching = [to_float(r["spectral_centroid_hz"]) for r in rows
                        if r["pipeline"] == pipeline and r["prompt_tag"] == pt]
            vals.append(np.mean(matching) if matching else 0.0)
        values[PIPELINE_LABEL[pipeline]] = vals

    create_grouped_bar_chart(
        categories, [PIPELINE_LABEL[p] for p in PIPELINE_ORDER], values,
        "Exp 7: Spectral Centroid at Each Pipeline's Exp 7 Settings",
        "Prompt", "Spectral Centroid (Hz)",
        FIG_DIR / "exp7_cross_pipeline_spectral.png")

    # Fig 23: 3×3 spectrogram grid (3 pipelines × 3 prompts)
    audio_paths = []
    labels = []
    for pt in prompt_tags:
        for pipeline in PIPELINE_ORDER:
            prefix = {"audioldm2": "ga22b", "audioldm": "ga22c", "musicldm": "ga22d"}[pipeline]
            fname = f"{prefix}_exp7_{pt}_seed42.wav"
            fpath = audio_folder(exp_dir) / fname
            if fpath.exists():
                audio_paths.append(fpath)
                labels.append(f"{PIPELINE_LABEL[pipeline]} — {pt}")

    if audio_paths:
        create_spectrogram_panel(
            audio_paths, labels,
            "Exp 7: Cross-Pipeline Spectrograms (Exp 7 Settings × 3 Prompts)",
            FIG_DIR / "exp7_cross_pipeline_spectrogram_grid.png",
            figsize_per_row=2.0)

    # Fig 24: Runtime comparison
    runtime_values = {}
    for pipeline in PIPELINE_ORDER:
        vals = []
        for pt in prompt_tags:
            matching = [to_float(r["generation_time_sec"]) for r in rows
                        if r["pipeline"] == pipeline and r["prompt_tag"] == pt]
            vals.append(np.mean(matching) if matching else 0.0)
        runtime_values[PIPELINE_LABEL[pipeline]] = vals

    create_grouped_bar_chart(
        categories, [PIPELINE_LABEL[p] for p in PIPELINE_ORDER], runtime_values,
        "Exp 7: Generation Time at Each Pipeline's Exp 7 Settings",
        "Prompt", "Generation Time (s)",
        FIG_DIR / "exp7_cross_pipeline_runtime.png")

    # Fig 25: Trade-off summary table
    # Aggregate across all exp7 rows per pipeline
    col_headers = ["Pipeline", "Avg Spectral Centroid (Hz)", "Avg RMS",
                   "Avg Runtime (s)", "Steps", "Guidance Scale"]
    table_rows = []
    for pipeline in PIPELINE_ORDER:
        p_rows = [r for r in rows if r["pipeline"] == pipeline]
        if not p_rows:
            continue
        avg_centroid = np.mean([to_float(r["spectral_centroid_hz"]) for r in p_rows])
        avg_rms = np.mean([to_float(r["waveform_rms"]) for r in p_rows])
        avg_runtime = np.mean([to_float(r["generation_time_sec"]) for r in p_rows])
        steps = p_rows[0]["num_inference_steps"]
        gs = p_rows[0]["guidance_scale"]
        table_rows.append([PIPELINE_LABEL[pipeline],
                           f"{avg_centroid:.1f}", f"{avg_rms:.4f}",
                           f"{avg_runtime:.2f}", steps, gs])

    create_table_figure(
        col_headers, table_rows,
        "Exp 7: Means at Each Pipeline's Exp 7 Settings",
        FIG_DIR / "exp7_cross_pipeline_tradeoff_table.png")


# ══════════════════════════════════════════════════════════════════════════
# FIGURE MAP CSV
# ══════════════════════════════════════════════════════════════════════════

SEEDS_NOTE = "means over seeds 42, 123, and 456; bands show plus or minus one population SD across seeds"
FIGURES = [
    ("exp1_baseline_spectrograms.png", "Exp 1", "exp1_baselines.csv and WAVs",
     "Spectrograms (linear frequency) of each pipeline's baseline clip at its script defaults"),
    ("exp2_step_count_spectral_centroid.png", "Exp 2", "exp2_step_count.csv",
     f"Spectral centroid against denoising steps (10 to 200) per pipeline; {SEEDS_NOTE}"),
    ("exp2_step_count_rms.png", "Exp 2", "exp2_step_count.csv",
     f"Waveform RMS against denoising steps per pipeline; {SEEDS_NOTE}"),
    ("exp2_step_count_runtime.png", "Exp 2", "exp2_step_count.csv",
     f"Generation time against denoising steps per pipeline; {SEEDS_NOTE}"),
    ("exp2_step_count_spectrogram_panel.png", "Exp 2", "WAVs",
     "Spectrograms at 10, 50, and 200 steps per pipeline, seed 42"),
    ("exp2_step_count_seed_variance.png", "Exp 2", "exp2_step_count.csv",
     "Population SD of spectral centroid across the three seeds at each step count, per pipeline"),
    ("exp3_guidance_spectral_centroid.png", "Exp 3", "exp3_guidance_scale.csv",
     f"Spectral centroid against guidance scale (1.0 = guidance off) per pipeline; {SEEDS_NOTE}"),
    ("exp3_guidance_rms.png", "Exp 3", "exp3_guidance_scale.csv",
     f"Waveform RMS against guidance scale per pipeline; {SEEDS_NOTE}"),
    ("exp3_guidance_spectrogram_panel.png", "Exp 3", "WAVs",
     "Spectrograms at guidance 1.0, 3.5, and 7.5 per pipeline, seed 42"),
    ("exp3_guidance_runtime.png", "Exp 3", "exp3_guidance_scale.csv",
     f"Generation time against guidance scale per pipeline; {SEEDS_NOTE}"),
    ("exp4_prompt_spectral_centroid.png", "Exp 4", "exp4_prompt_variation.csv",
     "Mean spectral centroid over the three seeds for each of the five prompts, grouped by pipeline"),
    ("exp4_prompt_spectrogram_panel.png", "Exp 4", "WAVs",
     "Spectrograms for the prompts 'Music' and the ambient synth prompt per pipeline, seed 42"),
    ("exp4_prompt_sensitivity_heatmap.png", "Exp 4", "exp4_prompt_variation.csv",
     "Absolute difference between each prompt's mean spectral centroid and the mean over the pipeline's five prompts"),
    ("exp4_prompt_rms_comparison.png", "Exp 4", "exp4_prompt_variation.csv",
     "Mean waveform RMS over the three seeds for each prompt, grouped by pipeline"),
    ("exp5_duration_spectral_centroid.png", "Exp 5", "exp5_duration.csv",
     f"Spectral centroid against requested length (2.5 to 20 s) per pipeline; {SEEDS_NOTE}"),
    ("exp5_duration_runtime.png", "Exp 5", "exp5_duration.csv",
     f"Generation time against requested length per pipeline; {SEEDS_NOTE}"),
    ("exp5_duration_spectrogram_panel.png", "Exp 5", "WAVs",
     "Spectrograms at 2.5, 5, 10, and 20 s per pipeline, seed 42"),
    ("exp5_duration_actual_vs_requested.png", "Exp 5", "exp5_duration.csv",
     "Output length divided by requested length per pipeline (the pipelines trim the waveform to the requested length)"),
    ("exp6_seed_reproducibility_l2.png", "Exp 6", "exp6_seed_reproducibility.csv and WAVs",
     "RMS of the sample-wise difference between the two runs of each seed, averaged over seeds, per pipeline"),
    ("exp6_cross_seed_variation.png", "Exp 6", "exp6_seed_reproducibility.csv",
     "Population SD of spectral centroid across the three seeds (run 1) per pipeline"),
    ("exp6_seed_spectrogram_panel.png", "Exp 6", "WAVs",
     "Spectrograms of both runs with seed 42 per pipeline"),
    ("exp7_cross_pipeline_spectral.png", "Exp 7", "exp7_cross_pipeline.csv",
     "Spectral centroid per prompt and pipeline at the Exp 7 settings (steps and guidance with the highest mean RMS in Exp 2 and Exp 3), seed 42"),
    ("exp7_cross_pipeline_spectrogram_grid.png", "Exp 7", "WAVs",
     "Spectrograms of the nine Exp 7 clips (three prompts by three pipelines)"),
    ("exp7_cross_pipeline_runtime.png", "Exp 7", "exp7_cross_pipeline.csv",
     "Generation time per prompt and pipeline at the Exp 7 settings"),
    ("exp7_cross_pipeline_tradeoff_table.png", "Exp 7", "exp7_cross_pipeline.csv",
     "Table of mean spectral centroid, RMS, and generation time per pipeline at the Exp 7 settings, with the steps and guidance used"),
    ("exp7_cross_pipeline_tradeoff_table_v2.png", "Exp 7", "exp7_cross_pipeline.csv",
     "The same table transposed (gen_tradeoff_table_v2.py)"),
]


def create_figure_map():
    """Write figure_map.csv: each figure, its experiment, its data, and what it plots."""
    map_path = REPORT_FIGS / "figure_map.csv"
    with open(map_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["#", "Figure Name", "Experiment", "Source", "Description"])
        for i, (name, exp, source, desc) in enumerate(FIGURES, 1):
            writer.writerow([i, name, exp, source, desc])
    print(f"\n[Map] figure_map.csv: {len(FIGURES)} figures")


# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════

def main():
    global AUDIO_ROOT
    ap = argparse.ArgumentParser(description="Draw the HW15 report figures from the experiment CSVs.")
    ap.add_argument("--audio-root", default=str(EXP_ROOT),
                    help="folder with the hw15_experiments layout holding the WAVs (default: hw15_experiments)")
    args = ap.parse_args()
    AUDIO_ROOT = Path(args.audio_root)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    set_pipeline_labels()

    print("=" * 70)
    print("HW15 Figure Generation")
    print("=" * 70)
    gen_exp1_figures()
    gen_exp2_figures()
    gen_exp3_figures()
    gen_exp4_figures()
    gen_exp5_figures()
    gen_exp6_figures()
    gen_exp7_figures()
    create_figure_map()
    print("\nFigure generation complete.")


if __name__ == "__main__":
    main()
