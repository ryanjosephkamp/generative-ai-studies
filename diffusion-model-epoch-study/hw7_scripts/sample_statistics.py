"""Read the 120 final samples back out of a run's figures and compute per-image statistics.

Usage:
    python sample_statistics.py [path/to/run_folder]

With no argument it reads the Colab run in hw7_output/colab_results/hw7_results_20260208_185411/.
For each model (GA7Fepoch51 to GA7Fepoch60) it reads the three final figures, GA7E_results/GA7E_<epoch>.png,
GA7G_results/GA7G_final.png, and GA7H_results/GA7H_final.png. Each figure shows four 64 x 64 samples that
matplotlib enlarged with nearest-neighbor resampling, so every original pixel is a uniform block and is read
back from the block's center. The script checks that the blocks are uniform and that the recovered images
reproduce the statistics stored in all_results.json, then writes next to the JSON:

    sample_statistics.csv   one row per image: epoch, sampler, index, and its statistics
    sample_statistics.md    the check against all_results.json and the differences between models
    samples_grid.png        all 120 samples, one row per model, four per sampler
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import stats

DEFAULT_RUN = (Path(__file__).resolve().parent.parent / 'hw7_output' / 'colab_results'
               / 'hw7_results_20260208_185411')
SAMPLERS = ['GA7E', 'GA7G', 'GA7H']
SIZE = 64


def figure_paths(run_dir, epoch):
    d = Path(run_dir) / f'GA7Fepoch{epoch}'
    return [d / 'GA7E_results' / f'GA7E_{epoch}.png',
            d / 'GA7G_results' / 'GA7G_final.png',
            d / 'GA7H_results' / 'GA7H_final.png']


def _image_boxes(a):
    """Find the rows and the four column ranges of the image panels (runs of non-white pixels)."""
    nonwhite = (a[..., :3] < 250).any(-1)
    rows = np.where(nonwhite.mean(1) > 0.5)[0]
    r0, r1 = rows.min(), rows.max() + 1
    cols = nonwhite[r0:r1].mean(0) > 0.5
    runs, start = [], None
    for x, v in enumerate(cols):
        if v and start is None:
            start = x
        if not v and start is not None:
            runs.append((start, x))
            start = None
    if start is not None:
        runs.append((start, len(cols)))
    return r0, r1, [r for r in runs if r[1] - r[0] > 200]


def read_figure(path):
    """Return the four 64 x 64 x 3 uint8 images in a figure and the largest center-to-offset difference."""
    a = np.asarray(Image.open(path).convert('RGB')).astype(np.int16)
    r0, r1, runs = _image_boxes(a)
    if len(runs) != 4:
        raise ValueError(f'{path}: found {len(runs)} image panels, expected 4')
    H = r1 - r0
    # Pure-white edge columns can make a panel look narrower than it is. The panels are square and evenly
    # spaced, so a narrow panel is placed from the spacing of the full-width ones. (Its blocks would look
    # uniform at any whole-block shift, so uniformity alone can't place it.)
    full = [i for i, (c0, c1) in enumerate(runs) if c1 - c0 == H]
    if len(full) < 2:
        raise ValueError(f'{path}: {len(full)} full-width panels, need 2 to place the others')
    slope, start = np.polyfit(full, [runs[i][0] for i in full], 1)
    images, worst = [], 0
    for i, (c0, c1) in enumerate(runs):
        if c1 - c0 != H:
            c0 = int(np.floor(start + slope * i + 0.5))
            c1 = c0 + H
        ys = r0 + (np.arange(SIZE) + 0.5) * H / SIZE
        xs = c0 + (np.arange(SIZE) + 0.5) * (c1 - c0) / SIZE
        img = a[ys.astype(int)][:, xs.astype(int)]
        dy, dx = H / SIZE * 0.25, (c1 - c0) / SIZE * 0.25
        alt = a[(ys - dy).astype(int)][:, (xs + dx).astype(int)]
        worst = max(worst, int(np.abs(img - alt).max()))
        images.append(img.astype(np.uint8))
    return images, worst


def recover_samples(run_dir, epochs=range(51, 61)):
    """Return an array of shape (len(epochs) * 12, 64, 64, 3): per epoch, four images from each sampler in turn."""
    out, worst = [], 0
    for e in epochs:
        for p in figure_paths(run_dir, e):
            imgs, w = read_figure(p)
            out += imgs
            worst = max(worst, w)
    return np.stack(out), worst


def image_statistics(img):
    """The notebook's statistics of one image (cell 11), plus mean R, G, B and blue minus red."""
    a = img.astype(np.float64) / 255.0
    g = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    return {
        'mean_r': a[..., 0].mean(), 'mean_g': a[..., 1].mean(), 'mean_b': a[..., 2].mean(),
        'mean_brightness': g.mean(), 'std_brightness': g.std(), 'dynamic_range': g.max() - g.min(),
        'edge_density': (np.abs(np.diff(g, axis=1)).mean() + np.abs(np.diff(g, axis=0)).mean()) / 2,
        'blue_minus_red': a[..., 2].mean() - a[..., 0].mean(),
    }


def between_share(groups):
    """Share of the variance that lies between groups (one-way intraclass correlation, equal group sizes)."""
    n = len(groups[0])
    ms_b = n * np.var([g.mean() for g in groups], ddof=1)
    ms_w = np.mean([g.var(ddof=1) for g in groups])
    return (ms_b - ms_w) / (ms_b + (n - 1) * ms_w)


def sampler_test(values, model, sampler):
    """F test for samplers in the model-by-script layout (balanced, with interaction), against the variation
    within each model and script."""
    grand = values.mean()
    M, S = np.unique(model), np.unique(sampler)
    cell = {(m, s): values[(model == m) & (sampler == s)] for m in M for s in S}
    n = len(next(iter(cell.values())))
    mm = {m: values[model == m].mean() for m in M}
    sm = {s: values[sampler == s].mean() for s in S}
    ss_s = len(M) * n * sum((sm[s] - grand) ** 2 for s in S)
    ss_w = sum(((v - v.mean()) ** 2).sum() for v in cell.values())
    df_s, df_w = len(S) - 1, len(M) * len(S) * (n - 1)
    F = (ss_s / df_s) / (ss_w / df_w)
    return F, stats.f.sf(F, df_s, df_w)


def make_grid(images, epochs, path, scale=2, gap=2, label_w=56, top=44, font_size=30):
    """Draw all samples, one row per model: four GA7E, four GA7G, four GA7H, with a wider gap between samplers.
    The labels use DejaVu Sans, the font that ships with matplotlib."""
    from matplotlib import font_manager
    from PIL import ImageDraw, ImageFont
    font = ImageFont.truetype(font_manager.findfont('DejaVu Sans'), font_size)
    n_rows = len(epochs)
    tile = SIZE * scale
    group_gap = 4 * gap
    width = label_w + 12 * tile + 11 * gap + 2 * (group_gap - gap)
    height = top + n_rows * tile + (n_rows - 1) * gap
    canvas = Image.new('RGB', (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for si, name in enumerate(SAMPLERS):
        x0 = label_w + si * (4 * tile + 3 * gap + group_gap)
        draw.text((x0 + 2 * tile + 1.5 * gap, top / 2), name, fill=(40, 40, 40), font=font, anchor='mm')
    for r, e in enumerate(epochs):
        y = top + r * (tile + gap)
        draw.text((label_w - 10, y + tile / 2), str(e), fill=(40, 40, 40), font=font, anchor='rm')
        for c in range(12):
            si, k = divmod(c, 4)
            x = label_w + si * (4 * tile + 3 * gap + group_gap) + k * (tile + gap)
            im = Image.fromarray(images[r * 12 + c]).resize((tile, tile), Image.NEAREST)
            canvas.paste(im, (x, y))
    canvas.save(path)


def main(run_dir):
    run_dir = Path(run_dir)
    epochs = list(range(51, 61))
    imgs, worst = recover_samples(run_dir, epochs)
    data = json.load(open(run_dir / 'all_results.json'))
    res = {int(k): v for k, v in data['results'].items()}

    rows = []
    for i, img in enumerate(imgs):
        e = epochs[i // 12]
        s = SAMPLERS[(i % 12) // 4]
        rows.append({'epoch': e, 'sampler': s, 'index': i % 4 + 1, **image_statistics(img)})
    keys = list(image_statistics(imgs[0]).keys())
    with open(run_dir / 'sample_statistics.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['epoch', 'sampler', 'index'] + keys)
        for r in rows:
            w.writerow([r['epoch'], r['sampler'], r['index']] + [f'{r[k]:.6f}' for k in keys])

    L = ['# Sample statistics\n\n',
         f'Computed by `hw7_scripts/sample_statistics.py` from the final figures of the {len(epochs)} models in '
         f'`{run_dir.name}`: {len(imgs)} images, {len(imgs) // len(epochs)} per model (four per sampler).\n\n',
         f'Recovery: every 64 x 64 image is read from block centers; the largest difference between a block\'s center '
         f'and a point a quarter-block away is {worst} (0 means every block is uniform).\n\n',
         '## Check against all_results.json\n\n',
         'Recovered minus stored, over the ten models (the stored values are means over each set of four images):\n\n',
         '| Sampler | Statistic | Mean difference | Largest absolute difference |\n|---|---|---|---|\n']
    for s in SAMPLERS:
        for k in ['mean_brightness', 'std_brightness', 'dynamic_range', 'edge_density']:
            diffs = []
            for e in epochs:
                vals = [r[k] for r in rows if r['epoch'] == e and r['sampler'] == s]
                diffs.append(np.mean(vals) - res[e - 50][f'{s.lower()}_stats'][f'avg_{k}'])
            diffs = np.array(diffs)
            L.append(f'| {s} | {k.replace("_", " ")} | {diffs.mean():+.1e} | {np.abs(diffs).max():.1e} |\n')
    L.append('\n')

    model = np.repeat(np.arange(len(epochs)), 12)
    sampler = np.tile(np.repeat(np.arange(3), 4), len(epochs))
    L.append('## Differences between models (12 images each)\n\n')
    L.append('One-way ANOVA and Kruskal-Wallis across the ten models; the share of variance between models; Spearman '
             'correlation of the model means with epoch; and an F test for samplers in the model-by-script layout, '
             'against the variation within each model and script.\n\n')
    L.append('| Statistic | ANOVA F | p | Kruskal-Wallis p | Between-model share | Spearman ρ with epoch | p | '
             'Samplers F | p | SD over all images |\n|---|---|---|---|---|---|---|---|---|---|\n')
    for k in ['blue_minus_red', 'mean_brightness', 'std_brightness', 'dynamic_range', 'edge_density']:
        v = np.array([r[k] for r in rows])
        groups = [v[model == m] for m in range(len(epochs))]
        an = stats.f_oneway(*groups)
        kw = stats.kruskal(*groups)
        sp = stats.spearmanr(epochs, [g.mean() for g in groups])
        fs, ps = sampler_test(v, model, sampler)
        L.append(f'| {k.replace("_", " ")} | {an.statistic:.2f} | {an.pvalue:.1e} | {kw.pvalue:.1e} | '
                 f'{between_share(groups):.2f} | {sp.correlation:+.2f} | {sp.pvalue:.2f} | {fs:.2f} | {ps:.2f} | '
                 f'{v.std(ddof=1):.4f} |\n')
    L.append('\n## Color by model\n\n| Epoch | Mean R | Mean G | Mean B | Brightness | Blue − red | Images bluer than red |\n'
             '|---|---|---|---|---|---|---|\n')
    for m, e in enumerate(epochs):
        sel = [r for r in rows if r['epoch'] == e]
        br = np.array([r['blue_minus_red'] for r in sel])
        L.append(f'| {e} | {np.mean([r["mean_r"] for r in sel]):.3f} | {np.mean([r["mean_g"] for r in sel]):.3f} | '
                 f'{np.mean([r["mean_b"] for r in sel]):.3f} | {np.mean([r["mean_brightness"] for r in sel]):.3f} | '
                 f'{br.mean():+.3f} | {int((br > 0).sum())} of {len(br)} |\n')
    with open(run_dir / 'sample_statistics.md', 'w') as f:
        f.write(''.join(L))
    make_grid(imgs, epochs, run_dir / 'samples_grid.png')
    return run_dir


if __name__ == '__main__':
    out = main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_RUN)
    print(f'Wrote sample_statistics.csv, sample_statistics.md, and samples_grid.png to {out}')
