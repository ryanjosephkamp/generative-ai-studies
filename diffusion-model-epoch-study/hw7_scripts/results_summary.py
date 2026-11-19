"""Summarize one run's training losses, image statistics, and timing from all_results.json.

Usage:
    python results_summary.py [path/to/all_results.json]

With no argument it reads the Colab run in
hw7_output/colab_results/hw7_results_20260208_185411/. It writes three files next to the JSON:

    loss_by_run.csv     one row per training epoch: run, extra epochs, total epochs, epoch in run, loss
    loss_by_run.png     every run's per-epoch loss against total epochs, with each run's first epoch marked
    results_summary.md  the tables and statistics below, all computed from the JSON

Each run reloads the 50-epoch checkpoint and trains k more epochs with a new optimizer, so the runs
are independent of each other but the epochs inside a run are not. The tests on the losses count
each run once: the first epoch against the mean of the rest of its run, and one slope per run for
the epochs after the first. A pooled regression over all later epochs is printed for reference; it
treats the epochs as independent.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEFAULT_RUN = (Path(__file__).resolve().parent.parent / 'hw7_output' / 'colab_results'
               / 'hw7_results_20260208_185411' / 'all_results.json')
SAMPLERS = ['ga7e', 'ga7g', 'ga7h']
STATISTICS = [
    ('avg_mean_brightness', 'brightness'),
    ('avg_std_brightness', 'brightness SD'),
    ('avg_dynamic_range', 'dynamic range'),
    ('avg_edge_density', 'edge density'),
]
FIRST_COLOR = '#2a78d6'
LATER_COLOR = '#52514e'
LINE_COLOR = '#b8b7b0'
BAND_COLOR = '#ecebe6'


def load(path):
    with open(path) as f:
        data = json.load(f)
    runs = {int(k): v for k, v in data['results'].items()}
    return data, runs


def fmt_p(p):
    if p < 0.001:
        return f'{p:.1e}'
    return f'{p:.3f}'


def loss_statistics(runs):
    """Statistics of the per-epoch losses. Returns a dict of plain numbers and lists."""
    keys = sorted(runs)
    losses = {k: np.asarray(runs[k]['epoch_losses'], dtype=float) for k in keys}
    first = np.array([losses[k][0] for k in keys])
    later = np.concatenate([losses[k][1:] for k in keys]) if any(len(losses[k]) > 1 for k in keys) else np.array([])
    out = {'keys': keys, 'losses': losses, 'first': first, 'later': later}
    allv = np.concatenate([losses[k] for k in keys])
    out['all'] = allv

    multi = [k for k in keys if len(losses[k]) >= 2]
    out['multi'] = multi
    out['rising_runs'] = [k for k in multi if np.any(np.diff(losses[k]) > 0)]

    # First epoch against the mean of the rest of the same run; one value per run.
    diff = np.array([losses[k][0] - losses[k][1:].mean() for k in multi])
    out['first_minus_rest'] = diff
    if len(diff) >= 2:
        out['first_rel'] = np.array([(losses[k][0] - losses[k][1:].mean()) / losses[k][1:].mean() for k in multi])
        out['n_first_higher'] = int((diff > 0).sum())
        out['sign_p'] = stats.binomtest(out['n_first_higher'], len(diff), 0.5).pvalue
        tt = stats.ttest_1samp(diff, 0.0)
        out['paired_t'] = float(tt.statistic)
        out['paired_p'] = float(tt.pvalue)
        out['paired_ci'] = stats.t.interval(0.95, len(diff) - 1, loc=diff.mean(),
                                             scale=diff.std(ddof=1) / np.sqrt(len(diff)))
        out['wilcoxon_p'] = float(stats.wilcoxon(diff).pvalue) if np.any(diff != 0) else float('nan')

    # One least-squares slope per run over its epochs after the first (runs with two or more of them).
    slopes = []
    for k in keys:
        x = losses[k][1:]
        if len(x) >= 2:
            slopes.append(stats.linregress(np.arange(len(x)), x).slope)
    slopes = np.array(slopes)
    out['run_slopes'] = slopes
    if len(slopes) >= 2:
        out['slope_mean'] = float(slopes.mean())
        out['slope_ci'] = stats.t.interval(0.95, len(slopes) - 1, loc=slopes.mean(),
                                           scale=slopes.std(ddof=1) / np.sqrt(len(slopes)))
        out['slope_t_p'] = float(stats.ttest_1samp(slopes, 0.0).pvalue)
        out['n_slopes_up'] = int((slopes > 0).sum())
        out['slope_sign_p'] = stats.binomtest(out['n_slopes_up'], len(slopes), 0.5).pvalue

    # Pooled regression over all later epochs (treats epochs as independent; for reference only).
    if len(later) >= 3:
        epochs = np.concatenate([np.arange(2, len(losses[k]) + 1) for k in keys])
        lr = stats.linregress(epochs, later)
        q = stats.t.ppf(0.975, len(later) - 2)
        out['pooled'] = {'slope': lr.slope, 'se': lr.stderr, 'p': lr.pvalue,
                         'ci': (lr.slope - q * lr.stderr, lr.slope + q * lr.stderr)}

    last = np.array([losses[k][-1] for k in keys])
    out['last'] = last
    if len(keys) >= 3:
        sp = stats.spearmanr(keys, last)
        out['last_spearman'] = (float(sp.correlation), float(sp.pvalue))
    return out


def image_statistics(runs):
    """Spearman correlation of each sampler's statistic with total epochs, and Friedman tests across samplers."""
    keys = sorted(runs)
    total = [runs[k]['total_epochs'] for k in keys]
    rows = []
    for s in SAMPLERS:
        for key, name in STATISTICS:
            vals = [runs[k][f'{s}_stats'].get(key) for k in keys]
            if any(v is None for v in vals) or len(vals) < 3:
                continue
            sp = stats.spearmanr(total, vals)
            rows.append({'sampler': s.upper(), 'statistic': name, 'first': vals[0], 'last': vals[-1],
                         'mean': float(np.mean(vals)), 'sd': float(np.std(vals, ddof=1)),
                         'rho': float(sp.correlation), 'p': float(sp.pvalue)})
    friedman = []
    if len(keys) >= 3:
        for key, name in STATISTICS:
            m = np.array([[runs[k][f'{s}_stats'][key] for s in SAMPLERS] for k in keys])
            fr = stats.friedmanchisquare(*m.T)
            friedman.append({'statistic': name, 'chi2': float(fr.statistic), 'p': float(fr.pvalue),
                             'means': m.mean(0).tolist()})
    return rows, friedman


def write_loss_csv(ls, runs, path):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['run', 'extra_epochs', 'total_epochs', 'epoch_in_run', 'loss'])
        for k in ls['keys']:
            for j, v in enumerate(ls['losses'][k], start=1):
                w.writerow([k, k, runs[k]['total_epochs'] - k + j, j, f'{v:.6f}'])


def plot_losses(ls, runs, path):
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=200)
    later = ls['later']
    if len(later) >= 2:
        m, s = later.mean(), later.std(ddof=1)
        ax.axhspan(m - 2 * s, m + 2 * s, color=BAND_COLOR, zorder=0,
                   label=f'Later epochs: mean ± 2 SD ({m - 2 * s:.4f} to {m + 2 * s:.4f})')
    for k in ls['keys']:
        x = ls['losses'][k]
        base = runs[k]['total_epochs'] - k
        e = np.arange(base + 1, base + len(x) + 1)
        ax.plot(e, x, color=LINE_COLOR, linewidth=1.0, zorder=1)
        ax.plot(e[1:], x[1:], 'o', color=LATER_COLOR, markersize=3.5, zorder=2)
    fe = [runs[k]['total_epochs'] - k + 1 for k in ls['keys']]
    ax.plot(fe, ls['first'], 'o', color=FIRST_COLOR, markersize=6, markeredgecolor='white',
            markeredgewidth=1.0, zorder=3, label='First epoch of a run (all start from the same weights)')
    ax.plot([], [], 'o', color=LATER_COLOR, markersize=3.5, label='Later epochs; lines join one run')
    ax.set_xlabel('Total epochs (50-epoch checkpoint + epochs of this run)')
    ax.set_ylabel('Training loss (mean of the epoch\'s batches)')
    lo = min(ls['all'].min(), (later.mean() - 2 * later.std(ddof=1)) if len(later) >= 2 else ls['all'].min())
    hi = max(ls['all'].max(), (later.mean() + 2 * later.std(ddof=1)) if len(later) >= 2 else ls['all'].max())
    pad = 0.08 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad * 3.5)
    xs = sorted({runs[k]['total_epochs'] - k + j for k in ls['keys'] for j in range(1, len(ls['losses'][k]) + 1)})
    ax.set_xticks(xs)
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    ax.grid(axis='y', color='#e4e3dd', linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc='upper right', fontsize=7, frameon=False)
    ax.tick_params(labelsize=8)
    ax.xaxis.label.set_size(8)
    ax.yaxis.label.set_size(8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_markdown(data, runs, ls, img_rows, friedman, path, json_name):
    meta = data.get('metadata', {})
    cfg = meta.get('config', {})
    L = []
    L.append('# Results summary\n\n')
    L.append(f'Computed by `hw7_scripts/results_summary.py` from `{json_name}` '
             f'(run `{meta.get("timestamp", "unknown")}`, device {meta.get("gpu_name", meta.get("device", "unknown"))}).\n\n')
    L.append(f'Setup recorded in the file: {len(runs)} runs; run k reloads the {cfg.get("base_epoch", "?")}-epoch checkpoint '
             f'and trains k more epochs with a new optimizer at learning rate {cfg.get("learning_rate", "not recorded")}; '
             f'batch size {cfg.get("batch_size", "?")}; {cfg.get("num_generated_images", "?")} images per sampler per model.\n\n')

    L.append('## Training loss by run\n\n')
    L.append('Each value is the mean of the batch losses during one epoch, recorded while training on the training '
             'images, with one random timestep and noise draw per image.\n\n')
    maxlen = max(len(ls['losses'][k]) for k in ls['keys'])
    base = runs[ls['keys'][0]]['total_epochs'] - ls['keys'][0]
    L.append('| Run | ' + ' | '.join(f'Epoch {base + j}' for j in range(1, maxlen + 1)) + ' | Run mean | Last |\n')
    L.append('|---' * (maxlen + 3) + '|\n')
    for k in ls['keys']:
        x = ls['losses'][k]
        b = runs[k]['total_epochs'] - k
        cells = [''] * maxlen
        for j, v in enumerate(x):
            cells[b - base + j] = f'{v:.6f}'
        L.append(f'| {k} | ' + ' | '.join(cells) + f' | {x.mean():.6f} | {x[-1]:.6f} |\n')
    a = ls['all']
    L.append(f'\nAll {len(a)} epochs: minimum {a.min():.6f}, maximum {a.max():.6f}, mean {a.mean():.6f}, '
             f'SD {a.std(ddof=1):.6f}.\n\n')

    f = ls['first']
    L.append('## First epoch of each run\n\n')
    L.append(f'The {len(f)} first epochs all start from the same weights with the same settings: mean {f.mean():.6f}, '
             f'SD {f.std(ddof=1):.6f} ({f.std(ddof=1) / f.mean() * 100:.1f}% of the mean), '
             f'range {f.min():.6f} to {f.max():.6f}.\n\n')
    lt = ls['later']
    if len(lt):
        L.append(f'The {len(lt)} later epochs (second and after): mean {lt.mean():.6f}, SD {lt.std(ddof=1):.6f}, '
                 f'range {lt.min():.6f} to {lt.max():.6f}.\n\n')
    if 'n_first_higher' in ls:
        d = ls['first_minus_rest']
        L.append(f'First epoch minus the mean of the rest of its run, for the {len(d)} runs with two or more epochs: '
                 + ', '.join(f'{v:+.6f}' for v in d) + '.\n\n')
        L.append(f'- Higher in {ls["n_first_higher"]} of {len(d)} runs; mean difference {d.mean():+.6f} '
                 f'(95% interval {ls["paired_ci"][0]:+.6f} to {ls["paired_ci"][1]:+.6f}), '
                 f'{ls["first_rel"].mean() * 100:+.1f}% of the rest of the run on average.\n')
        L.append(f'- Tests with one value per run: sign test p = {fmt_p(ls["sign_p"])}; one-sample t on the differences '
                 f't = {ls["paired_t"]:.2f}, p = {fmt_p(ls["paired_p"])}; Wilcoxon signed-rank p = {fmt_p(ls["wilcoxon_p"])}.\n')
        L.append('- The per-batch losses are not in the file, so the loss within an epoch cannot be shown.\n\n')

    L.append('## Epochs after the first\n\n')
    if len(ls['multi']):
        L.append(f'Runs whose loss rose at least once from one epoch to the next: {len(ls["rising_runs"])} of '
                 f'{len(ls["multi"])} runs with two or more epochs'
                 + (f' (runs {", ".join(str(k) for k in ls["rising_runs"])})' if ls['rising_runs'] else '') + '.\n\n')
    if 'slope_mean' in ls:
        s = ls['run_slopes']
        L.append(f'One least-squares slope per run over its later epochs ({len(s)} runs with two or more later epochs), '
                 'in loss per epoch: ' + ', '.join(f'{v:+.6f}' for v in s) + '.\n\n')
        L.append(f'- Mean slope {ls["slope_mean"]:+.6f} per epoch (95% interval {ls["slope_ci"][0]:+.6f} to '
                 f'{ls["slope_ci"][1]:+.6f}; t-test p = {fmt_p(ls["slope_t_p"])}); positive in {ls["n_slopes_up"]} of '
                 f'{len(s)} runs (sign test p = {fmt_p(ls["slope_sign_p"])}).\n')
    if 'pooled' in ls:
        p = ls['pooled']
        L.append(f'- For reference, a single regression over all {len(lt)} later epochs, which treats them as '
                 f'independent: slope {p["slope"]:+.7f} per epoch (SE {p["se"]:.7f}, p = {fmt_p(p["p"])}, 95% interval '
                 f'{p["ci"][0]:+.6f} to {p["ci"][1]:+.6f}).\n')
    if 'last_spearman' in ls:
        r, pv = ls['last_spearman']
        L.append(f'- Last-epoch loss against run length: Spearman {r:+.3f}, p = {fmt_p(pv)}.\n')
    L.append('\n')

    L.append('## Image statistics against total epochs\n\n')
    L.append('Each value is the mean over one model\'s images from one sampler. Statistics of the gray image '
             '(0.299 R + 0.587 G + 0.114 B): brightness is its mean, brightness SD its standard deviation, dynamic '
             'range its maximum minus minimum, and edge density the mean absolute difference between horizontally '
             'and vertically neighboring pixels, averaged over the two directions.\n\n')
    L.append('| Sampler | Statistic | First model | Last model | Mean | SD over models | Spearman ρ with epochs | p |\n')
    L.append('|---|---|---|---|---|---|---|---|\n')
    for r in img_rows:
        L.append(f'| {r["sampler"]} | {r["statistic"]} | {r["first"]:.4f} | {r["last"]:.4f} | {r["mean"]:.4f} | '
                 f'{r["sd"]:.4f} | {r["rho"]:+.3f} | {fmt_p(r["p"])} |\n')
    if img_rows:
        n_sig = sum(r['p'] < 0.05 for r in img_rows)
        L.append(f'\nSeries with p < 0.05: {n_sig} of {len(img_rows)} (no correction for the number of series).\n\n')
    if friedman:
        L.append('Differences between the three samplers, Friedman test with the models as blocks:\n\n')
        L.append('| Statistic | Mean GA7E | Mean GA7G | Mean GA7H | χ² | p |\n|---|---|---|---|---|---|\n')
        for r in friedman:
            L.append(f'| {r["statistic"]} | {r["means"][0]:.4f} | {r["means"][1]:.4f} | {r["means"][2]:.4f} | '
                     f'{r["chi2"]:.2f} | {fmt_p(r["p"])} |\n')
        L.append('\n')

    timing = data.get('timing') or []
    if timing:
        L.append('## Timing\n\n')
        cols = [c for c in ['train_time_sec', 'ga7e_time_sec', 'ga7g_time_sec', 'ga7h_time_sec', 'total_time_sec']
                if c in timing[0]]
        L.append('| Extra epochs | ' + ' | '.join(c.replace('_time_sec', ' (s)') for c in cols) + ' |\n')
        L.append('|---' * (len(cols) + 1) + '|\n')
        for t in timing:
            L.append(f'| {t["additional_epochs"]} | ' + ' | '.join(f'{t[c]:.2f}' for c in cols) + ' |\n')
        means = {c: np.mean([t[c] for t in timing]) for c in cols}
        L.append('| Mean | ' + ' | '.join(f'{means[c]:.2f}' for c in cols) + ' |\n\n')
        if 'train_time_sec' in cols and len(timing) >= 2:
            fit = stats.linregress([t['additional_epochs'] for t in timing], [t['train_time_sec'] for t in timing])
            L.append(f'Training time against extra epochs: {fit.slope:.2f} s per epoch plus {fit.intercept:.2f} s.\n')
        if 'total_execution_time_sec' in meta:
            L.append(f'Whole run: {meta["total_execution_time_sec"]:.1f} s.\n')
    with open(path, 'w') as fh:
        fh.write(''.join(L))


def summarize(json_path):
    json_path = Path(json_path)
    data, runs = load(json_path)
    out_dir = json_path.parent
    ls = loss_statistics(runs)
    img_rows, friedman = image_statistics(runs)
    write_loss_csv(ls, runs, out_dir / 'loss_by_run.csv')
    plot_losses(ls, runs, out_dir / 'loss_by_run.png')
    write_markdown(data, runs, ls, img_rows, friedman, out_dir / 'results_summary.md', json_path.name)
    return out_dir


if __name__ == '__main__':
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_RUN
    out = summarize(path)
    print(f'Wrote loss_by_run.csv, loss_by_run.png, and results_summary.md to {out}')
