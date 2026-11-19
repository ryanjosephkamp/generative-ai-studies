# Author: Ryan Kamp
# Affiliation: Department of Computer Science, University of Cincinnati
# Location: Cincinnati, OH, USA
# GitHub: https://github.com/ryanjosephkamp
# Course: CS6078 Generative AI
# Assignment: Assignment 9 – Denoising and Classifier-Free Guidance with Stable Diffusion
# Date: February 26, 2026
# report_generator.py

"""
Report generation module for experiment-level outputs.

Produces a detailed experiment markdown report and ensures the metrics CSV
is complete. The comprehensive IEEE markdown report and LaTeX report are
composed separately after analyzing these experiment outputs.
"""

import os
import json
import pandas as pd
import numpy as np

from config import AUTHOR_INFO, COURSE_INFO, DEFAULT_PARAMS
from utils import print_section_header, print_subsection_header


# ============================================================================
# Experiment Markdown Report Generator
# ============================================================================

def generate_experiment_report(
    exp_dir: str,
    metrics_df: pd.DataFrame,
    figure_paths: dict,
    config: dict,
) -> str:
    """
    Generate a detailed experiment markdown report capturing as much
    information about the experiment as possible.

    This report captures all quantitative data and analysis results
    for use in composing the formal comprehensive IEEE markdown and LaTeX reports.

    Args:
        exp_dir: Experiment directory.
        metrics_df: DataFrame with all metrics.
        figure_paths: Dict of figure category -> list of paths.
        config: Experiment configuration dict.

    Returns:
        Path to the generated experiment report.
    """
    print("  Generating detailed experiment markdown report...")

    report_path = os.path.join(exp_dir, "experiment_report.md")

    # Compute summary stats
    stats = _compute_report_stats(metrics_df)

    # Get parameter info
    steps_values = sorted(metrics_df["num_inference_steps"].unique())
    guidance_values = sorted(metrics_df["guidance_scale"].unique())
    total_cases = len(metrics_df)

    # Assignment-specific cases analysis
    assignment_analysis = _analyze_assignment_cases(metrics_df)

    # Per-metric detailed breakdowns
    metric_breakdowns = _compute_metric_breakdowns(metrics_df, steps_values, guidance_values)

    # Figure listing
    figure_listing = _format_figure_listing(figure_paths)

    # Correlation analysis
    correlation_analysis = _compute_correlations(metrics_df)

    # Top/bottom cases
    extreme_cases = _find_extreme_cases(metrics_df)

    # Steps-grouped summary
    steps_summary = _compute_steps_grouped_summary(metrics_df)

    # Guidance-grouped summary
    guidance_summary = _compute_guidance_grouped_summary(metrics_df)

    # Extract param_grid_info values (cannot use nested dict default inside f-string)
    _pginfo = config.get('param_grid_info', {})
    _step_inc = _pginfo.get('step_inc', 'N/A')
    _guidance_inc = _pginfo.get('guidance_inc', 'N/A')

    report = f"""# Experiment Report: Denoising and Classifier-Free Guidance with Stable Diffusion

## Parametric Study of Inference Steps and Guidance Scale on Image Generation Quality

---

**Author:** {AUTHOR_INFO['name']}
**Affiliation:** {AUTHOR_INFO['affiliation']}
**Location:** {AUTHOR_INFO['location']}
**GitHub:** {AUTHOR_INFO['github']}

**Course:** {COURSE_INFO['course']}
**Assignment:** {COURSE_INFO['assignment']}
**Date:** {COURSE_INFO['date']}

**Experiment ID:** {os.path.basename(exp_dir)}
**Timestamp:** {config.get('timestamp', 'N/A')}

---

## 1. Experiment Configuration

### 1.1 Model Configuration

| Property | Value |
|----------|-------|
| Model | `{config.get('model_id', DEFAULT_PARAMS['model_id'])}` |
| Text Prompt | "{config.get('prompt', DEFAULT_PARAMS['prompt'])}" |
| Image Size | {config.get('height', 512)}x{config.get('width', 512)} |
| Random Seed | {config.get('seed', 42)} |
| Latent Shape | 1x4x64x64 |
| VAE Compression | 8x (512->64 per spatial dimension) |
| Preset | {config.get('preset', 'N/A')} |

### 1.2 Parameter Grid

| Parameter | Min | Max | Increment | Count |
|-----------|-----|-----|-----------|-------|
| `num_inference_steps` | {steps_values[0]} | {steps_values[-1]} | {_step_inc} | {len(steps_values)} |
| `guidance_scale` | {guidance_values[0]:.1f} | {guidance_values[-1]:.1f} | {_guidance_inc} | {len(guidance_values)} |
| **Total cases** | | | | **{total_cases}** |

Steps values: {steps_values}
Guidance values: {[round(g, 2) for g in guidance_values]}

### 1.3 Hardware & Software

| Component | Details |
|-----------|---------|
| Platform | {config.get('platform', 'N/A')} |
| Device | {config.get('device', 'N/A')} |
| GPU | {config.get('gpu_name', 'N/A')} |
| GPU Memory | {config.get('gpu_memory', 'N/A')} |
| PyTorch | {config.get('pytorch_version', 'N/A')} |
| CUDA Available | {config.get('cuda_available', 'N/A')} |

### 1.4 Full Configuration JSON

```json
{json.dumps(config, indent=2, default=str)}
```

---

## 2. Overall Summary Statistics

| Metric | Mean | Std | Min | Max | Median |
|--------|------|-----|-----|-----|--------|
| mean_pixel | {stats['overall_mean_pixel']:.6f} | {stats['overall_std_pixel']:.6f} | {metrics_df['mean_pixel'].min():.6f} | {metrics_df['mean_pixel'].max():.6f} | {metrics_df['mean_pixel'].median():.6f} |
| std_pixel | {metrics_df['std_pixel'].mean():.6f} | {metrics_df['std_pixel'].std():.6f} | {metrics_df['std_pixel'].min():.6f} | {metrics_df['std_pixel'].max():.6f} | {metrics_df['std_pixel'].median():.6f} |
| saturation_pct | {stats['mean_saturation']:.4f} | {metrics_df['saturation_pct'].std():.4f} | {metrics_df['saturation_pct'].min():.4f} | {stats['max_saturation']:.4f} | {metrics_df['saturation_pct'].median():.4f} |
| dynamic_range | {metrics_df['dynamic_range'].mean():.6f} | {metrics_df['dynamic_range'].std():.6f} | {metrics_df['dynamic_range'].min():.6f} | {metrics_df['dynamic_range'].max():.6f} | {metrics_df['dynamic_range'].median():.6f} |
| colorfulness | {metrics_df['colorfulness'].mean():.6f} | {metrics_df['colorfulness'].std():.6f} | {metrics_df['colorfulness'].min():.6f} | {metrics_df['colorfulness'].max():.6f} | {metrics_df['colorfulness'].median():.6f} |
| entropy | {stats['mean_entropy']:.4f} | {metrics_df['entropy'].std():.4f} | {stats['min_entropy']:.4f} | {stats['max_entropy']:.4f} | {metrics_df['entropy'].median():.4f} |
| generation_time_sec | {stats['mean_time']:.3f} | {metrics_df['generation_time_sec'].std():.3f} | {metrics_df['generation_time_sec'].min():.3f} | {metrics_df['generation_time_sec'].max():.3f} | {metrics_df['generation_time_sec'].median():.3f} |

**Total experiment time:** {stats['total_time']:.1f} seconds ({stats['total_time']/60:.1f} minutes)

---

## 3. Assignment-Required Cases Analysis

{assignment_analysis}

---

## 4. Metrics Grouped by Inference Steps

{steps_summary}

---

## 5. Metrics Grouped by Guidance Scale

{guidance_summary}

---

## 6. Per-Metric Detailed Analysis

{metric_breakdowns}

---

## 7. Correlation Analysis

{correlation_analysis}

---

## 8. Extreme Cases (Best/Worst)

{extreme_cases}

---

## 9. Generated Figures

All analysis figures are saved in the `figures/` subdirectory of this experiment folder.

{figure_listing}

---

## 10. Generated Images

Individual per-case images are saved in `images/individual/`.
Each case directory (`steps_NNN_guidance_NN.N/`) contains:
- `step_first.png` -- Image after the first denoising step
- `step_middle.png` -- Image at the midpoint of denoising
- `step_last.png` -- Image after the last denoising step
- `final.png` -- Final decoded image (with matplotlib title overlay)
- `final_hq.png` -- Final decoded image (high quality, no overlay)

Total per-case directories: {total_cases}

---

## 11. Complete Metrics Table (First 20 & Last 10 rows)

{_format_metrics_table_full(metrics_df)}

---

## 12. Output Directory Structure

```
{os.path.basename(exp_dir)}/
+-- figures/                    # Analysis figures (heatmaps, plots, mosaics)
+-- images/
|   +-- individual/             # Per-case images
|       +-- steps_NNN_guidance_NN.N/
|           +-- step_first.png
|           +-- step_middle.png
|           +-- step_last.png
|           +-- final.png
|           +-- final_hq.png
+-- data/
|   +-- metrics.csv             # Quantitative metrics for all cases
+-- experiment_report.md        # This report
+-- console_printout.md         # Full console output log
+-- experiment_config.json      # Full configuration dump
```

---

*Report generated: {config.get('timestamp', 'N/A')}*
*Experiment ID: {os.path.basename(exp_dir)}*
"""

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"    Saved: {report_path}")
    return report_path


# ============================================================================
# Report Orchestrator
# ============================================================================

def generate_reports(
    exp_dir: str,
    metrics_csv_path: str,
    figure_paths: dict,
    config: dict,
) -> dict:
    """
    Generate experiment-level reports (experiment markdown report only).

    The comprehensive IEEE markdown and LaTeX reports are composed
    separately from the experiment outputs (this report + CSV + figures).

    Args:
        exp_dir: Experiment directory.
        metrics_csv_path: Path to metrics CSV.
        figure_paths: Dict of figure paths.
        config: Experiment configuration.

    Returns:
        Dict mapping report names to file paths.
    """
    print_section_header("Generating Experiment Report")

    df = pd.read_csv(metrics_csv_path)

    report_path = generate_experiment_report(exp_dir, df, figure_paths, config)

    print()
    print(f"  Experiment report generated:")
    print(f"    Markdown: {report_path}")
    print()
    print("  NOTE: Comprehensive IEEE markdown and LaTeX reports are")
    print("  composed separately after reviewing experiment results.")
    print()

    return {"experiment_report": report_path}


# ============================================================================
# Helper Functions
# ============================================================================

def _compute_report_stats(df: pd.DataFrame) -> dict:
    """Compute summary statistics for the report."""
    return {
        "overall_mean_pixel": df["mean_pixel"].mean(),
        "overall_std_pixel": df["mean_pixel"].std(),
        "min_entropy": df["entropy"].min(),
        "max_entropy": df["entropy"].max(),
        "mean_entropy": df["entropy"].mean(),
        "mean_saturation": df["saturation_pct"].mean(),
        "max_saturation": df["saturation_pct"].max(),
        "total_time": df["generation_time_sec"].sum(),
        "mean_time": df["generation_time_sec"].mean(),
    }


def _analyze_assignment_cases(df: pd.DataFrame) -> str:
    """Generate detailed markdown analysis for the assignment-required cases."""
    cases = [
        (30, 7.5, "Baseline", "Standard generation with default parameters"),
        (10, 7.5, "Reduced Steps", "Fewer denoising iterations with standard guidance"),
        (30, 0.0, "No Guidance", "Full denoising but text prompt ignored"),
    ]

    lines = ["### Assignment Cases Comparison\n"]
    lines.append("| Case | Steps | Guidance | Mean Pixel | Std Pixel | Saturation % | Dynamic Range | Colorfulness | Entropy | Time (s) |")
    lines.append("|------|-------|----------|------------|-----------|-------------|---------------|-------------|---------|----------|")

    case_data = []
    for steps, guidance, label, desc in cases:
        row = df[(df["num_inference_steps"] == steps) & (abs(df["guidance_scale"] - guidance) < 0.01)]
        if len(row) > 0:
            r = row.iloc[0]
            lines.append(
                f"| {label} | {steps} | {guidance:.1f} | "
                f"{r['mean_pixel']:.4f} | {r['std_pixel']:.4f} | "
                f"{r['saturation_pct']:.2f} | {r['dynamic_range']:.4f} | "
                f"{r['colorfulness']:.4f} | {r['entropy']:.2f} | "
                f"{r['generation_time_sec']:.3f} |"
            )
            case_data.append((label, desc, r))
        else:
            lines.append(f"| {label} | {steps} | {guidance:.1f} | N/A | N/A | N/A | N/A | N/A | N/A | N/A |")

    lines.append("")

    # Detailed per-case observations
    if len(case_data) >= 2:
        lines.append("### Detailed Case Observations\n")
        for label, desc, r in case_data:
            lines.append(f"**{label}** (steps={int(r['num_inference_steps'])}, guidance={r['guidance_scale']:.1f}):")
            lines.append(f"- Description: {desc}")
            lines.append(f"- Mean pixel intensity: {r['mean_pixel']:.6f}")
            lines.append(f"- Pixel standard deviation: {r['std_pixel']:.6f}")
            lines.append(f"- Saturation: {r['saturation_pct']:.4f}%")
            lines.append(f"- Dynamic range: {r['dynamic_range']:.6f}")
            lines.append(f"- Colorfulness: {r['colorfulness']:.6f}")
            lines.append(f"- Entropy: {r['entropy']:.4f} bits")
            lines.append(f"- Generation time: {r['generation_time_sec']:.3f}s")
            lines.append("")

        # Pairwise comparisons
        if len(case_data) >= 3:
            baseline = case_data[0][2]
            reduced = case_data[1][2]
            no_guide = case_data[2][2]

            lines.append("### Pairwise Comparisons\n")
            lines.append("**Baseline vs Reduced Steps (30->10 steps):**")
            for metric in ["mean_pixel", "std_pixel", "saturation_pct", "entropy"]:
                diff = reduced[metric] - baseline[metric]
                pct = (diff / baseline[metric] * 100) if baseline[metric] != 0 else 0
                lines.append(f"- {metric}: {diff:+.4f} ({pct:+.1f}%)")
            lines.append(f"- Time speedup: {baseline['generation_time_sec']/max(reduced['generation_time_sec'], 0.001):.1f}x")
            lines.append("")

            lines.append("**Baseline vs No Guidance (guidance 7.5->0.0):**")
            for metric in ["mean_pixel", "std_pixel", "saturation_pct", "entropy"]:
                diff = no_guide[metric] - baseline[metric]
                pct = (diff / baseline[metric] * 100) if baseline[metric] != 0 else 0
                lines.append(f"- {metric}: {diff:+.4f} ({pct:+.1f}%)")
            lines.append("")

    return "\n".join(lines)


def _compute_metric_breakdowns(df: pd.DataFrame, steps_values: list, guidance_values: list) -> str:
    """Generate detailed per-metric analysis."""
    lines = []
    metrics = [
        ("mean_pixel", "Mean Pixel Intensity", "Average pixel value across all channels (0-1 range)"),
        ("std_pixel", "Pixel Standard Deviation", "Spread of pixel values; higher = more contrast"),
        ("saturation_pct", "Saturation Percentage", "% of pixels near 0 or 1 (< 0.02 or > 0.98)"),
        ("dynamic_range", "Dynamic Range", "Difference between max and min pixel values"),
        ("colorfulness", "Colorfulness", "Standard deviation of per-channel means"),
        ("entropy", "Entropy (bits)", "Shannon entropy of pixel histogram; higher = more information"),
        ("generation_time_sec", "Generation Time (seconds)", "Wall-clock time per case"),
    ]

    for col, title, desc in metrics:
        if col not in df.columns:
            continue
        lines.append(f"### {title}\n")
        lines.append(f"*{desc}*\n")
        lines.append(f"- Overall: {df[col].mean():.6f} +/- {df[col].std():.6f}")
        lines.append(f"- Range: [{df[col].min():.6f}, {df[col].max():.6f}]")
        lines.append(f"- Median: {df[col].median():.6f}")
        lines.append(f"- 25th percentile: {df[col].quantile(0.25):.6f}")
        lines.append(f"- 75th percentile: {df[col].quantile(0.75):.6f}")

        # Variation by steps
        steps_grouped = df.groupby("num_inference_steps")[col].agg(["mean", "std"])
        lines.append(f"\n**By num_inference_steps:**\n")
        lines.append("| Steps | Mean | Std |")
        lines.append("|-------|------|-----|")
        for s in steps_values:
            if s in steps_grouped.index:
                lines.append(f"| {s} | {steps_grouped.loc[s, 'mean']:.6f} | {steps_grouped.loc[s, 'std']:.6f} |")

        # Variation by guidance
        guidance_grouped = df.groupby("guidance_scale")[col].agg(["mean", "std"])
        lines.append(f"\n**By guidance_scale:**\n")
        lines.append("| Guidance | Mean | Std |")
        lines.append("|----------|------|-----|")
        for g in guidance_values:
            closest = guidance_grouped.index[np.argmin(np.abs(guidance_grouped.index - g))]
            lines.append(f"| {g:.1f} | {guidance_grouped.loc[closest, 'mean']:.6f} | {guidance_grouped.loc[closest, 'std']:.6f} |")

        lines.append("")

    return "\n".join(lines)


def _compute_correlations(df: pd.DataFrame) -> str:
    """Compute correlations between metrics."""
    numeric_cols = ["num_inference_steps", "guidance_scale", "mean_pixel", "std_pixel",
                    "saturation_pct", "dynamic_range", "colorfulness", "entropy", "generation_time_sec"]
    available = [c for c in numeric_cols if c in df.columns]

    if len(available) < 2:
        return "Insufficient data for correlation analysis."

    corr = df[available].corr()

    lines = ["### Pearson Correlation Matrix\n"]
    # Header
    header = "| | " + " | ".join(available) + " |"
    sep = "|---| " + " | ".join(["---"] * len(available)) + " |"
    lines.append(header)
    lines.append(sep)

    for row_name in available:
        vals = " | ".join(f"{corr.loc[row_name, col]:.3f}" for col in available)
        lines.append(f"| {row_name} | {vals} |")

    lines.append("")

    # Key correlations
    lines.append("### Notable Correlations\n")
    pairs = []
    for i, c1 in enumerate(available):
        for j, c2 in enumerate(available):
            if j > i:
                r = corr.loc[c1, c2]
                pairs.append((abs(r), r, c1, c2))

    pairs.sort(reverse=True)
    for _, r, c1, c2 in pairs[:10]:
        strength = "strong" if abs(r) > 0.7 else "moderate" if abs(r) > 0.4 else "weak"
        direction = "positive" if r > 0 else "negative"
        lines.append(f"- **{c1}** <-> **{c2}**: r = {r:.3f} ({strength} {direction})")

    lines.append("")
    return "\n".join(lines)


def _find_extreme_cases(df: pd.DataFrame) -> str:
    """Find the extreme (best/worst) cases for each metric."""
    lines = []
    metrics = ["mean_pixel", "std_pixel", "saturation_pct", "entropy", "generation_time_sec"]

    for metric in metrics:
        if metric not in df.columns:
            continue
        idx_max = df[metric].idxmax()
        idx_min = df[metric].idxmin()
        row_max = df.loc[idx_max]
        row_min = df.loc[idx_min]

        lines.append(f"### {metric}\n")
        lines.append(f"- **Highest:** {row_max[metric]:.6f} at steps={int(row_max['num_inference_steps'])}, guidance={row_max['guidance_scale']:.1f}")
        lines.append(f"- **Lowest:** {row_min[metric]:.6f} at steps={int(row_min['num_inference_steps'])}, guidance={row_min['guidance_scale']:.1f}")
        lines.append("")

    return "\n".join(lines)


def _compute_steps_grouped_summary(df: pd.DataFrame) -> str:
    """Summary of all metrics grouped by num_inference_steps."""
    metrics = ["mean_pixel", "std_pixel", "saturation_pct", "entropy", "generation_time_sec"]
    available = [m for m in metrics if m in df.columns]

    if not available:
        return "No metrics available."

    grouped = df.groupby("num_inference_steps")[available].agg(["mean", "std"])

    lines = []
    header_parts = ["Steps"]
    for m in available:
        header_parts.extend([f"{m} (mean)", f"{m} (std)"])

    lines.append("| " + " | ".join(header_parts) + " |")
    lines.append("| " + " | ".join(["---"] * len(header_parts)) + " |")

    for steps in sorted(df["num_inference_steps"].unique()):
        row_parts = [str(steps)]
        for m in available:
            row_parts.append(f"{grouped.loc[steps, (m, 'mean')]:.4f}")
            row_parts.append(f"{grouped.loc[steps, (m, 'std')]:.4f}")
        lines.append("| " + " | ".join(row_parts) + " |")

    return "\n".join(lines)


def _compute_guidance_grouped_summary(df: pd.DataFrame) -> str:
    """Summary of all metrics grouped by guidance_scale."""
    metrics = ["mean_pixel", "std_pixel", "saturation_pct", "entropy", "generation_time_sec"]
    available = [m for m in metrics if m in df.columns]

    if not available:
        return "No metrics available."

    grouped = df.groupby("guidance_scale")[available].agg(["mean", "std"])

    lines = []
    header_parts = ["Guidance"]
    for m in available:
        header_parts.extend([f"{m} (mean)", f"{m} (std)"])

    lines.append("| " + " | ".join(header_parts) + " |")
    lines.append("| " + " | ".join(["---"] * len(header_parts)) + " |")

    for guidance in sorted(df["guidance_scale"].unique()):
        row_parts = [f"{guidance:.1f}"]
        for m in available:
            row_parts.append(f"{grouped.loc[guidance, (m, 'mean')]:.4f}")
            row_parts.append(f"{grouped.loc[guidance, (m, 'std')]:.4f}")
        lines.append("| " + " | ".join(row_parts) + " |")

    return "\n".join(lines)


def _format_figure_listing(figure_paths: dict) -> str:
    """Format a listing of all generated figures."""
    lines = ["| # | Category | Filename | Path |",
             "|---|----------|----------|------|"]
    count = 0
    for category, paths in figure_paths.items():
        for p in paths:
            count += 1
            fname = os.path.basename(p)
            lines.append(f"| {count} | {category} | `{fname}` | `figures/{fname}` |")

    if count == 0:
        return "No figures were generated."

    lines.insert(0, f"**Total figures generated: {count}**\n")
    return "\n".join(lines)


def _format_metrics_table_full(df: pd.DataFrame) -> str:
    """Format the complete metrics table (truncated for very large datasets)."""
    def _df_to_md(frame: pd.DataFrame) -> str:
        try:
            return frame.to_markdown(index=False)
        except (ImportError, TypeError):
            cols = list(frame.columns)
            header = "| " + " | ".join(str(c) for c in cols) + " |"
            sep = "| " + " | ".join(["---"] * len(cols)) + " |"
            rows = []
            for _, row in frame.iterrows():
                rows.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
            return "\n".join([header, sep] + rows)

    if len(df) > 30:
        top = df.head(20)
        bottom = df.tail(10)
        parts = [
            f"*Showing first 20 and last 10 of {len(df)} total cases:*\n",
            _df_to_md(top),
            f"\n... ({len(df) - 30} rows omitted) ...\n",
            _df_to_md(bottom),
        ]
    else:
        parts = [_df_to_md(df)]

    return "\n".join(parts)
