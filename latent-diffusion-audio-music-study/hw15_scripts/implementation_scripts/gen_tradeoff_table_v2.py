#!/usr/bin/env python3
"""
Generate a vertically oriented version of the Exp 7 summary table
(exp7_cross_pipeline_tradeoff_table_v2.png in hw15_reports/figures/).

Metrics are rows and pipelines are columns, for narrow page columns. The Exp 7
settings are each pipeline's step count and guidance scale with the highest
mean RMS in Exp 2 and Exp 3.
"""

from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hw15_figure_gen import PIPELINE_DISPLAY

# ── Paths ────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = PROJECT_ROOT / "hw15_experiments"
GROUP_B = EXP_ROOT / "group_b_duration_seed_cross"
REPORT_FIGS = PROJECT_ROOT / "hw15_reports" / "figures"

PIPELINE_ORDER = ["audioldm2", "audioldm", "musicldm"]


def to_float(val, default=0.0):
    try:
        return float(val)
    except (ValueError, TypeError):
        return default


def read_csv(path):
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    csv_path = GROUP_B / "exp7_cross_pipeline" / "exp7_cross_pipeline.csv"
    rows = read_csv(csv_path)

    # Aggregate per pipeline
    pipeline_data = {}
    for pipeline in PIPELINE_ORDER:
        p_rows = [r for r in rows if r["pipeline"] == pipeline]
        if not p_rows:
            continue
        pipeline_data[pipeline] = {
            "Avg Spectral\nCentroid (Hz)": f"{np.mean([to_float(r['spectral_centroid_hz']) for r in p_rows]):.1f}",
            "Avg RMS\n(full scale = 1)": f"{np.mean([to_float(r['waveform_rms']) for r in p_rows]):.4f}",
            "Avg Runtime\n(seconds)": f"{np.mean([to_float(r['generation_time_sec']) for r in p_rows]):.2f}",
            "Steps": str(p_rows[0]["num_inference_steps"]),
            "Guidance\nScale": str(p_rows[0]["guidance_scale"]),
            "Run date": ", ".join(sorted(set(r["timestamp"][:10] for r in p_rows))),
        }

    # Build transposed table: rows = metrics, columns = pipelines
    metric_labels = list(next(iter(pipeline_data.values())).keys())
    col_headers = [PIPELINE_DISPLAY[p] for p in PIPELINE_ORDER if p in pipeline_data]
    cell_text = []
    for metric in metric_labels:
        row = [pipeline_data[p][metric] for p in PIPELINE_ORDER if p in pipeline_data]
        cell_text.append(row)

    # Row labels column
    n_rows = len(metric_labels)
    n_cols = len(col_headers)

    fig, ax = plt.subplots(figsize=(6, 4.0))
    ax.axis("off")

    table = ax.table(
        cellText=cell_text,
        rowLabels=metric_labels,
        colLabels=col_headers,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.15, 1.6)

    # Style header row (column headers)
    for j in range(n_cols):
        cell = table[0, j]
        cell.set_facecolor("#4472C4")
        cell.set_text_props(color="white", fontweight="bold", fontsize=10)

    # Style row-label column
    for i in range(n_rows):
        cell = table[i + 1, -1]  # row labels are at column index -1
        cell.set_facecolor("#D9E2F3")
        cell.set_text_props(fontweight="bold", fontsize=9)

    # Alternate row shading for data cells
    for i in range(n_rows):
        bg = "#F2F2F2" if i % 2 == 0 else "#FFFFFF"
        for j in range(n_cols):
            table[i + 1, j].set_facecolor(bg)

    ax.set_title("Exp 7: Means at Each Pipeline's Exp 7 Settings",
                 fontsize=13, fontweight="bold", pad=14)
    plt.tight_layout()

    REPORT_FIGS.mkdir(parents=True, exist_ok=True)
    save_path = REPORT_FIGS / "exp7_cross_pipeline_tradeoff_table_v2.png"
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"Saved: {save_path.name}")

    plt.close(fig)


if __name__ == "__main__":
    main()
