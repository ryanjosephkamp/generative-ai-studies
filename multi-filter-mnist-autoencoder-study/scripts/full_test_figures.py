"""Figures for the five-epoch comparison (run 20260130_171202) from its full-test results.

Reads full_test/full_test_summary.csv (written by evaluate_full_test.py), the run's training logs,
and, for the example grid, the seven saved models. Images are drawn on a fixed scale (black 0,
white 1), so a dim output looks dim.

Writes to <run folder>/full_test/figures/:
  filter_examples.png       three test digits and their seven filtered targets
  examples_saved_models.png the same three digits: target and model output for each filter
  error_and_baselines.png   test MSE of each model next to three baselines that use no model
  normalized_error.png      model MSE / target global variance and model MSE / mean-image MSE
  training_loss_curves.png  epoch-mean training loss, from the run's training logs

Usage (from the project folder):
  python scripts/full_test_figures.py [--models_dir DIR] [--data_root DIR]
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
from evaluate_full_test import COMPARISON_RUN, FILTERS, TIMESTAMP, load_mnist, make_pairs  # noqa: E402

EXAMPLES = [0, 1, 2]  # test-set indices drawn in the example figures
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#898781"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def read_summary():
    with open(COMPARISON_RUN / "full_test" / "full_test_summary.csv") as f:
        return {r["filter"]: {k: (v if k == "filter" else float(v)) for k, v in r.items()}
                for r in csv.DictReader(f)}


def gray(ax, img):
    ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def filter_examples(test_imgs, out):
    names = list(FILTERS)
    fig, axes = plt.subplots(len(EXAMPLES), len(names) + 1, figsize=(1.1 * (len(names) + 1), 1.2 * len(EXAMPLES)))
    for r, idx in enumerate(EXAMPLES):
        x = test_imgs[idx:idx + 1]
        gray(axes[r, 0], x[0] / 255.0)
        for c, name in enumerate(names, 1):
            _, y = make_pairs(x, FILTERS[name])
            gray(axes[r, c], y[0])
    for c, title in enumerate(["Input"] + names):
        axes[0, c].set_title(title.replace("_", "\n"), fontsize=12, color=INK)
    fig.savefig(out)
    plt.close(fig)


def examples_saved_models(test_imgs, models_dir, out):
    from notebook_model import AutoEncoder
    names = list(FILTERS)
    fig, axes = plt.subplots(len(names), 1 + 2 * len(EXAMPLES), figsize=(1.0 * (1 + 2 * len(EXAMPLES)), 1.05 * len(names)))
    x_all = test_imgs[EXAMPLES]
    for r, name in enumerate(names):
        model = AutoEncoder(1, 16)
        model.load_state_dict(torch.load(models_dir / f"model_{name.lower()}_{TIMESTAMP}.pt",
                                         map_location="cpu", weights_only=True))
        model.eval()
        x, y = make_pairs(x_all, FILTERS[name])
        with torch.inference_mode():
            p = model(torch.from_numpy(x).unsqueeze(1)).squeeze(1).numpy()
        axes[r, 0].text(0.95, 0.5, name.replace("_", " "), ha="right", va="center", fontsize=7, color=INK,
                        transform=axes[r, 0].transAxes)
        axes[r, 0].axis("off")
        for k in range(len(EXAMPLES)):
            gray(axes[r, 1 + 2 * k], y[k])
            gray(axes[r, 2 + 2 * k], p[k])
    for k in range(len(EXAMPLES)):
        axes[0, 1 + 2 * k].set_title("Target", fontsize=7, color=INK)
        axes[0, 2 + 2 * k].set_title("Model", fontsize=7, color=INK)
    fig.subplots_adjust(wspace=0.08, hspace=0.08)
    fig.savefig(out)
    plt.close(fig)


def error_and_baselines(s, out):
    names = sorted(s, key=lambda f: s[f]["model_mse"], reverse=True)
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    marks = [("model_mse", "Trained model", BLUE, "o", 7),
             ("identity_mse", "Input returned unchanged", ORANGE, "D", 5),
             ("affine_input_mse", "a x input + b (fitted on training images)", AQUA, "s", 5),
             ("mean_image_mse", "Mean filtered training image", GRAY, "^", 6)]
    for key, label, color, marker, size in marks:
        ax.plot([s[f][key] for f in names], y, linestyle="none", marker=marker, markersize=size,
                color=color, markeredgecolor="white", markeredgewidth=0.8, label=label, zorder=3)
    for i, f in enumerate(names):
        ax.text(s[f]["model_mse"] * 1.12, i + 0.22, f"{s[f]['model_mse']:.4f}", fontsize=7, color=MUTED)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels([f.replace("_", " ") for f in names], color=INK)
    ax.set_xlabel("Test MSE, all 10,000 test images (log scale)")
    ax.grid(axis="x", color=GRID, linewidth=0.6, which="both")
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=7.5)
    fig.savefig(out)
    plt.close(fig)


def normalized_error(s, out):
    names = sorted(s, key=lambda f: s[f]["model_over_mean_image"], reverse=True)
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(6.0, 2.9))
    pairs = [("model_over_mean_image", "Model MSE / mean-image MSE", BLUE, "o"),
             ("model_over_global_var", "Model MSE / MSE of one constant gray level (the target's variance over all test pixels)", ORANGE, "D")]
    for i, f in enumerate(names):
        ax.plot([s[f][pairs[0][0]], s[f][pairs[1][0]]], [i, i], color=GRID, linewidth=2, zorder=1)
    for key, label, color, marker in pairs:
        vals = [s[f][key] for f in names]
        ax.plot(vals, y, linestyle="none", marker=marker, markersize=7 if marker == "o" else 5.5, color=color,
                markeredgecolor="white", markeredgewidth=0.8, label=label, zorder=3)
    for i, f in enumerate(names):
        ax.text(s[f]["model_over_mean_image"] + 0.008, i + 0.2, f"{s[f]['model_over_mean_image']:.3f}",
                fontsize=7, color=MUTED)
    ax.set_xlim(0, 0.43)
    ax.set_yticks(y)
    ax.set_yticklabels([f.replace("_", " ") for f in names], color=INK)
    ax.set_xlabel("Share of the baseline's error left over (lower is better)")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, frameon=False, fontsize=7.5)
    fig.savefig(out)
    plt.close(fig)


def training_curves(out):
    names = list(FILTERS)
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    for name, color in zip(names, SERIES):
        with open(COMPARISON_RUN / "logs" / f"training_log_{name.lower()}_{TIMESTAMP}.csv") as f:
            rows = list(csv.DictReader(f))
        ep = [int(r["Epoch"]) for r in rows]
        loss = [float(r["Loss"]) for r in rows]
        ax.plot(ep, loss, color=color, linewidth=2, marker="o", markersize=4, label=name.replace("_", " "))
        ax.text(ep[-1] + 0.08, loss[-1], name.replace("_", " "), fontsize=7, color=MUTED, va="center")
    ax.set_yscale("log")
    ticks = [0.002, 0.005, 0.01, 0.02, 0.05]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xticks(range(1, 6))
    ax.set_xlim(0.8, 5.9)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Epoch-mean training loss (MSE, log scale)")
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, frameon=False, fontsize=7)
    fig.savefig(out)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data_root", default=str(REPO / "data"))
    p.add_argument("--models_dir", default=str(COMPARISON_RUN / "models"))
    args = p.parse_args()
    torch.set_num_threads(2)
    out = COMPARISON_RUN / "full_test" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    s = read_summary()
    test_imgs, _ = load_mnist(Path(args.data_root), False)
    filter_examples(test_imgs, out / "filter_examples.png")
    error_and_baselines(s, out / "error_and_baselines.png")
    normalized_error(s, out / "normalized_error.png")
    training_curves(out / "training_loss_curves.png")
    models_dir = Path(args.models_dir)
    if all((models_dir / f"model_{n.lower()}_{TIMESTAMP}.pt").exists() for n in FILTERS):
        examples_saved_models(test_imgs, models_dir, out / "examples_saved_models.png")
    else:
        print(f"Models not found in {models_dir}; skipped examples_saved_models.png")
    print(f"Wrote figures to {out}")


if __name__ == "__main__":
    main()
