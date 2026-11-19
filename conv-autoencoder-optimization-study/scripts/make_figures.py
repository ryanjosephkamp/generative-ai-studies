#!/usr/bin/env python3
"""
make_figures.py - Draw the study's figures from the saved results.

Reads the result files under results/ and writes PNGs to results/figures/:

    exp1_batch_size.png       test MSE, training loss (mean of the last 100
                              batches), CPU time, and updates per batch size
    exp1_training_loss.png    per-batch training loss for each batch size,
                              against training images seen
    exp2_epochs.png           per-batch training loss over three epochs, and
                              test MSE and training loss after each epoch
    exp3_runs.png             test MSE and run time of the 16 Experiment 3
                              runs, with the range of the seven runs that
                              share every training setting

When the saved models of the Experiment 1 and 2 runs are present (the scripts
write them under results/ next to the CSVs; they are not in the repository
because of their size), it also draws the first eight test images and their
reconstructions:

    exp1_reconstructions.png  one row per batch size
    exp2_reconstructions.png  one row per epoch

Usage:
    python scripts/make_figures.py
    python scripts/make_figures.py --models_dir /path/to/results --mnist_dir /path/to/MNIST/raw

--mnist_dir points at a folder with the raw MNIST test file
(t10k-images-idx3-ubyte, optionally .gz). Without it, the test images come
from the Hugging Face `datasets` MNIST copy that the experiment scripts use.
"""

import argparse
import gzip
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP1 = 'exp1_20260123_100554'
EXP2 = 'exp2_20260123_105916'
EXP3 = 'exp3_20260123_175305'

INK = '#0b0b0b'
INK_2 = '#52514e'
GRID = '#e4e3df'
SERIES = ['#2a78d6', '#eb6834', '#1baf7a']   # blue, orange, aqua
REPLICATE = '#9a9893'

plt.rcParams.update({
    'font.size': 10,
    'axes.edgecolor': INK_2,
    'axes.labelcolor': INK,
    'axes.titlesize': 11,
    'axes.titleweight': 'bold',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'axes.axisbelow': True,
    'grid.color': GRID,
    'grid.linewidth': 0.8,
    'xtick.color': INK_2,
    'ytick.color': INK_2,
    'legend.frameon': False,
    'savefig.dpi': 200,
    'savefig.bbox': 'tight',
})


def moving_average(values, window):
    window = max(1, int(window))
    if window == 1 or len(values) < window:
        return np.arange(len(values)), np.asarray(values)
    kernel = np.ones(window) / window
    return np.arange(window - 1, len(values)), np.convolve(values, kernel, mode='valid')


def log_ticks(ax, ticks):
    """Readable tick labels on a logarithmic y axis."""
    ax.set_yscale('log')
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    formatter = ScalarFormatter()
    formatter.set_scientific(False)
    ax.yaxis.set_major_formatter(formatter)


def save(fig, out_dir, name):
    path = os.path.join(out_dir, name)
    fig.savefig(path)
    plt.close(fig)
    print(f'  wrote {os.path.relpath(path, ROOT)}')


# ---------------------------------------------------------------------------
# Experiment 1: batch size
# ---------------------------------------------------------------------------

def load_exp1(results_dir):
    run = os.path.join(results_dir, EXP1)
    summary = pd.read_csv(os.path.join(run, f'experiment1_results_{EXP1[5:]}.csv'))
    logs = {}
    for bs in summary.batch_size:
        logs[bs] = pd.read_csv(os.path.join(run, f'batch_{bs}', f'training_log_bs{bs}_{EXP1[5:]}.csv'))['loss'].values
    return summary, logs


def figure_exp1(summary, logs, out_dir):
    sizes = list(summary.batch_size)
    x = np.arange(len(sizes))
    last100 = [logs[bs][-100:].mean() for bs in sizes]

    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5))
    panels = [
        (axes[0, 0], summary.eval_loss.values, 'Test MSE after one epoch', '{:.4f}'),
        (axes[0, 1], np.array(last100), 'Training loss, mean of last 100 batches', '{:.4f}'),
        (axes[1, 0], summary.train_time.values, 'Training time on CPU (s)', '{:.0f}'),
        (axes[1, 1], summary.num_updates.values, 'Parameter updates in the epoch', '{:d}'),
    ]
    for ax, values, title, fmt in panels:
        ax.bar(x, values, width=0.6, color=SERIES[0])
        ax.set_xticks(x, [str(s) for s in sizes])
        ax.set_xlabel('Batch size')
        ax.set_title(title, loc='left')
        ax.grid(axis='x', visible=False)
        for xi, v in zip(x, values):
            ax.annotate(fmt.format(int(v) if fmt == '{:d}' else v), (xi, v), xytext=(0, 3),
                        textcoords='offset points', ha='center', va='bottom', color=INK, fontsize=9)
        ax.set_ylim(0, max(values) * 1.15)
    fig.suptitle('Experiment 1: batch size, one epoch, learning rate 1e-4 (course model, CPU)',
                 x=0.02, ha='left', fontsize=11)
    fig.tight_layout()
    save(fig, out_dir, 'exp1_batch_size.png')

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for color, bs in zip(SERIES, sizes):
        losses = logs[bs]
        images = np.minimum((np.arange(len(losses)) + 1) * bs, 60000)
        idx, ma = moving_average(losses, round(3200 / bs))
        ax.plot(images[idx], ma, color=color, linewidth=2, label=f'batch size {bs} ({len(losses)} updates)')
    log_ticks(ax, [0.015, 0.02, 0.03, 0.05, 0.1, 0.2])
    ax.set_xlabel('Training images seen')
    ax.set_ylabel('Training MSE (moving average over about 3,200 images)')
    ax.set_title('Experiment 1: training loss during the epoch', loc='left')
    ax.legend()
    fig.tight_layout()
    save(fig, out_dir, 'exp1_training_loss.png')


# ---------------------------------------------------------------------------
# Experiment 2: three epochs
# ---------------------------------------------------------------------------

def load_exp2(results_dir):
    run = os.path.join(results_dir, EXP2)
    epochs = pd.read_csv(os.path.join(run, f'epoch_results_{EXP2[5:]}.csv'))
    log = pd.read_csv(os.path.join(run, f'training_log_{EXP2[5:]}.csv'))
    return epochs, log


def figure_exp2(epochs, log, out_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={'width_ratios': [1.6, 1]})

    losses = log['loss'].values
    idx, ma = moving_average(losses, 50)
    ax1.plot(np.arange(len(losses)), losses, color=SERIES[0], alpha=0.25, linewidth=0.8, label='per batch')
    ax1.plot(idx, ma, color=SERIES[0], linewidth=2, label='moving average, 50 batches')
    for boundary in log.groupby('epoch').size().cumsum().values[:-1]:
        ax1.axvline(boundary, color=INK_2, linestyle='--', linewidth=1)
    log_ticks(ax1, [0.01, 0.02, 0.05, 0.1, 0.2, 0.4])
    ax1.set_xlabel('Batch (938 per epoch)')
    ax1.set_ylabel('Training MSE')
    ax1.set_title('Training loss over three epochs', loc='left')
    ax1.legend(loc='upper right')

    last100 = log.groupby('epoch')['loss'].apply(lambda s: s.iloc[-100:].mean())
    e = epochs.epoch.values
    ax2.plot(e, epochs.eval_loss.values, color=SERIES[1], marker='o', markersize=7, linewidth=2,
             label='test MSE after the epoch')
    ax2.plot(e, last100.loc[e].values, color=SERIES[0], marker='s', markersize=7, linewidth=2,
             label='training loss, last 100 batches')
    for xi, v in zip(e, epochs.eval_loss.values):
        ax2.annotate(f'{v:.4f}', (xi, v), xytext=(0, -15), textcoords='offset points',
                     ha='center' if xi != e[0] else 'left', color=INK, fontsize=9)
    ax2.set_xticks(e)
    ax2.set_xlim(e[0] - 0.25, e[-1] + 0.25)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('MSE')
    ax2.set_title('After each epoch', loc='left')
    lo = min(epochs.eval_loss.min(), last100.min())
    hi = max(epochs.eval_loss.max(), last100.max())
    ax2.set_ylim(lo - 0.15 * (hi - lo) - 0.0005, hi + 0.15 * (hi - lo))
    ax2.legend(loc='upper right')
    fig.suptitle('Experiment 2: batch size 64 for three epochs (course model, CPU)',
                 x=0.02, ha='left', fontsize=11)
    fig.tight_layout()
    save(fig, out_dir, 'exp2_epochs.png')


# ---------------------------------------------------------------------------
# Experiment 3: one-epoch variants
# ---------------------------------------------------------------------------

EXP3_LABELS = [
    # (run, label, group, replicate)
    ('latent_2', 'latent size 2', 'Latent size', False),
    ('latent_8', 'latent size 8', 'Latent size', False),
    ('latent_16', 'latent size 16', 'Latent size', True),
    ('activation_none', 'linear output', 'Output', True),
    ('activation_sigmoid', 'sigmoid output', 'Output', False),
    ('lr_none', 'constant rate', 'Learning-rate schedule', True),
    ('lr_step', 'step: halve every 234 batches', 'Learning-rate schedule', False),
    ('lr_exponential', 'exponential: x0.99 per batch', 'Learning-rate schedule', False),
    ('lr_cosine', 'cosine to 0', 'Learning-rate schedule', False),
    ('lr_linear', 'linear to 0.1x', 'Learning-rate schedule', False),
    ('depth_shallow', 'shallow (5.5M parameters)', 'Model size', False),
    ('depth_standard', 'standard (22.2M)', 'Model size', True),
    ('depth_deep', 'wide decoder, "deep" (38.9M)', 'Model size', False),
    ('eval_interval_50', 'test pass every 50 batches', 'Evaluation interval', True),
    ('eval_interval_100', 'every 100 batches', 'Evaluation interval', True),
    ('eval_interval_200', 'every 200 batches', 'Evaluation interval', True),
]


def load_exp3(results_dir):
    path = os.path.join(results_dir, EXP3, f'experiment3_results_{EXP3[5:]}.csv')
    return pd.read_csv(path).set_index('experiment')


def figure_exp3(table, out_dir):
    runs = [r for r, _, _, _ in EXP3_LABELS]
    labels = [lab for _, lab, _, _ in EXP3_LABELS]
    groups = [g for _, _, g, _ in EXP3_LABELS]
    is_rep = np.array([rep for _, _, _, rep in EXP3_LABELS])
    mse = table.loc[runs, 'final_eval_loss'].values
    secs = table.loc[runs, 'time_seconds'].values
    rep_vals = mse[is_rep]
    lo, hi, mean = rep_vals.min(), rep_vals.max(), rep_vals.mean()

    # One row per run, with a gap between groups.
    y, pos, previous = [], 0.0, None
    for g in groups:
        if previous is not None and g != previous:
            pos += 0.6
        y.append(pos)
        pos += 1.0
        previous = g
    y = np.array(y)
    colors = np.where(is_rep, REPLICATE, SERIES[0])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 7.2), sharey=True,
                                   gridspec_kw={'width_ratios': [1.7, 1]})
    ax1.axvspan(lo, hi, color=REPLICATE, alpha=0.18, linewidth=0)
    ax1.axvline(mean, color=REPLICATE, linewidth=1)
    ax1.barh(y, mse, height=0.7, color=colors)
    for yi, v in zip(y, mse):
        ax1.annotate(f'{v:.4f}', (v, yi), xytext=(3, 0), textcoords='offset points',
                     va='center', color=INK, fontsize=8.5)
    ax1.set_xlim(0, mse.max() * 1.15)
    ax1.set_xlabel('Test MSE after one epoch')
    ax1.set_title('Test MSE', loc='left')
    ax1.grid(axis='y', visible=False)

    ax2.barh(y, secs, height=0.7, color=colors)
    for yi, v in zip(y, secs):
        ax2.annotate(f'{v:.0f}', (v, yi), xytext=(3, 0), textcoords='offset points',
                     va='center', color=INK, fontsize=8.5)
    ax2.set_xlim(0, secs.max() * 1.18)
    ax2.set_xlabel('Run time (s), including periodic test passes')
    ax2.set_title('Run time on an A100', loc='left')
    ax2.grid(axis='y', visible=False)

    ax1.set_yticks(y, labels)
    ax1.invert_yaxis()
    # Group names to the left of the first row of each group.
    seen = set()
    for yi, g in zip(y, groups):
        if g not in seen:
            seen.add(g)
            ax1.annotate(g, (0, yi), xytext=(-150, 13), textcoords='offset points',
                         fontsize=9, fontweight='bold', color=INK, annotation_clip=False)

    handles = [plt.Rectangle((0, 0), 1, 1, color=SERIES[0]),
               plt.Rectangle((0, 0), 1, 1, color=REPLICATE),
               plt.Rectangle((0, 0), 1, 1, color=REPLICATE, alpha=0.18)]
    fig.legend(handles, ['changed setting', 'replicate (same training settings as the standard run)',
                         f'range of the seven replicates, {lo:.4f} to {hi:.4f} (line: mean {mean:.4f})'],
               loc='lower left', bbox_to_anchor=(0.02, -0.02), ncol=2)
    fig.suptitle('Experiment 3: one epoch per run, batch size 64, configurable model (latent 16, linear output '
                 'unless stated)', x=0.02, ha='left', fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, out_dir, 'exp3_runs.png')


# ---------------------------------------------------------------------------
# Reconstructions from saved models (optional)
# ---------------------------------------------------------------------------

def load_test_images(mnist_dir, n=8):
    """First n MNIST test images as a float tensor in [0, 1], shape (n, 1, 28, 28)."""
    import torch
    if mnist_dir:
        for name in ('t10k-images-idx3-ubyte', 't10k-images-idx3-ubyte.gz'):
            path = os.path.join(mnist_dir, name)
            if os.path.exists(path):
                opener = gzip.open if name.endswith('.gz') else open
                with opener(path, 'rb') as f:
                    raw = f.read()
                images = np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(-1, 1, 28, 28)[:n]
                return torch.from_numpy(images.astype(np.float32) / 255.0)
        raise FileNotFoundError(f'no t10k-images-idx3-ubyte in {mnist_dir}')
    from datasets import load_dataset
    from torchvision import transforms
    test = load_dataset('mnist', split='test')
    to_tensor = transforms.ToTensor()
    return torch.stack([to_tensor(test[i]['image']) for i in range(n)])


def reconstruct(model_path, images):
    import torch
    sys.path.insert(0, os.path.join(ROOT, 'background_scripts'))
    from GA4E import AutoEncoder
    state = torch.load(model_path, map_location='cpu', weights_only=True)
    if isinstance(state, dict) and 'model_state_dict' in state:
        state = state['model_state_dict']
    model = AutoEncoder(1)
    model.load_state_dict(state)
    model.eval()
    with torch.inference_mode():
        return model(images).numpy()


def figure_reconstructions(rows, images, title, out_path):
    n = images.shape[0]
    fig, axes = plt.subplots(len(rows) + 1, n, figsize=(n * 1.05, (len(rows) + 1) * 1.15))
    all_rows = [('original', images.numpy())] + rows
    for r, (label, batch) in enumerate(all_rows):
        for c in range(n):
            ax = axes[r, c]
            ax.imshow(np.clip(batch[c, 0], 0, 1), cmap='gray_r', vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.grid(False)
        axes[r, 0].set_ylabel(label, rotation=0, ha='right', va='center', fontsize=9, color=INK)
    fig.suptitle(title, x=0.02, ha='left', fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f'  wrote {os.path.relpath(out_path, ROOT)}')


def figures_from_models(models_dir, mnist_dir, out_dir):
    exp1 = {bs: os.path.join(models_dir, EXP1, f'batch_{bs}', f'model_bs{bs}_{EXP1[5:]}.pt')
            for bs in (64, 128, 256)}
    exp2 = {ep: os.path.join(models_dir, EXP2, 'checkpoints', f'checkpoint_epoch{ep}_{EXP2[5:]}.pt')
            for ep in (1, 2, 3)}
    have1 = all(os.path.exists(p) for p in exp1.values())
    have2 = all(os.path.exists(p) for p in exp2.values())
    if not (have1 or have2):
        print('  saved models not found; skipping the reconstruction figures')
        return
    images = load_test_images(mnist_dir)
    if have1:
        rows = [(f'batch {bs}', reconstruct(p, images)) for bs, p in exp1.items()]
        figure_reconstructions(rows, images, 'Experiment 1: first eight test images, reconstructed after one epoch',
                               os.path.join(out_dir, 'exp1_reconstructions.png'))
    if have2:
        rows = [(f'epoch {ep}', reconstruct(p, images)) for ep, p in exp2.items()]
        figure_reconstructions(rows, images, 'Experiment 2: first eight test images, reconstructed after each epoch',
                               os.path.join(out_dir, 'exp2_reconstructions.png'))


def main():
    parser = argparse.ArgumentParser(description='Draw the study figures from the saved results.')
    parser.add_argument('--results_dir', default=os.path.join(ROOT, 'results'),
                        help='folder holding the run folders (default: results/)')
    parser.add_argument('--out_dir', default=None, help='output folder (default: <results_dir>/figures)')
    parser.add_argument('--models_dir', default=None,
                        help='folder with the saved models in the same layout as results/ (default: results_dir)')
    parser.add_argument('--mnist_dir', default=None,
                        help='folder with the raw MNIST test file; default: Hugging Face datasets')
    args = parser.parse_args()

    out_dir = args.out_dir or os.path.join(args.results_dir, 'figures')
    os.makedirs(out_dir, exist_ok=True)

    summary, logs = load_exp1(args.results_dir)
    figure_exp1(summary, logs, out_dir)
    epochs, log = load_exp2(args.results_dir)
    figure_exp2(epochs, log, out_dir)
    figure_exp3(load_exp3(args.results_dir), out_dir)
    figures_from_models(args.models_dir or args.results_dir, args.mnist_dir, out_dir)
    return 0


if __name__ == '__main__':
    sys.exit(main())
