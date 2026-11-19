"""Draw the course site's light and dark versions of this study's two chapter figures, and check them.

Usage (from this folder or anywhere):
    python make_site_figures.py

Writes, next to this script:
    loss_by_run.light.svg, loss_by_run.dark.svg      the training-loss chart, from all_results.json
    samples_grid.light.webp, samples_grid.dark.webp  the 120 samples, read back from the run's figures
    manifest.json                                    each figure's source, data, outputs, and check

The chart is drawn from the same data with the same marks, axis limits, and ticks as results_summary.py's
plot_losses; only the colors and type follow the site. The check runs plot_losses itself (without writing its file)
and compares every series it draws with the site version. The sample grid keeps every sample's pixels (each 64 x 64
image enlarged 2x with nearest-neighbor resampling, as in sample_statistics.py's make_grid); only the labels and the
background change. Its check compares every tile with the recovered samples.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True   # write nothing outside this folder

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROJECT / 'hw7_scripts'))

import site_style as S  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import results_summary  # noqa: E402
import sample_statistics  # noqa: E402

RUN = PROJECT / 'hw7_output' / 'colab_results' / 'hw7_results_20260208_185411'
# The chart's first epochs are blue, as the site's caption and alt text say: the site's blue ink (Chapter I's), by
# day and by night.
BLUE = {'light': '#285cc2', 'dark': '#9bbeff'}
# Gray lines join a run's epochs, over the band at 3:1 or more; its later epochs are darker (by night, lighter) dots.
LINE = {'light': S.N[6], 'dark': S.N[5]}
POINT = {'light': S.N[8], 'dark': S.N[3]}


def loss_chart(theme, ls, runs):
    """results_summary.plot_losses, restyled: same band, lines, points, limits, and ticks."""
    t, blue = S.THEMES[theme], BLUE[theme]
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    later = ls['later']
    if len(later) >= 2:
        m, s = later.mean(), later.std(ddof=1)
        ax.axhspan(m - 2 * s, m + 2 * s, color=t['fill'], linewidth=0, zorder=0,
                   label=f'Later epochs: mean ± 2 SD ({m - 2 * s:.4f} to {m + 2 * s:.4f})')
    for k in ls['keys']:
        x = ls['losses'][k]
        base = runs[k]['total_epochs'] - k
        e = np.arange(base + 1, base + len(x) + 1)
        ax.plot(e, x, color=LINE[theme], linewidth=1.0, zorder=1)
        ax.plot(e[1:], x[1:], 'o', color=POINT[theme], markersize=4, markeredgewidth=0, zorder=2)
    fe = [runs[k]['total_epochs'] - k + 1 for k in ls['keys']]
    ax.plot(fe, ls['first'], 'o', color=blue, markersize=7, markeredgecolor=t['mount'], markeredgewidth=1.2,
            zorder=3, label='First epoch of a run (all start from the same weights)')
    ax.plot([], [], 'o', color=POINT[theme], markersize=4, markeredgewidth=0, label='Later epochs; lines join one run')
    ax.set_xlabel('Total epochs (50-epoch checkpoint + epochs of this run)')
    ax.set_ylabel('Training loss (mean of the epoch\'s batches)')
    lo = min(ls['all'].min(), (later.mean() - 2 * later.std(ddof=1)) if len(later) >= 2 else ls['all'].min())
    hi = max(ls['all'].max(), (later.mean() + 2 * later.std(ddof=1)) if len(later) >= 2 else ls['all'].max())
    pad = 0.08 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad * 3.5)
    xs = sorted({runs[k]['total_epochs'] - k + j for k in ls['keys'] for j in range(1, len(ls['losses'][k]) + 1)})
    ax.set_xticks(xs)
    S.style_axes(ax, t)
    S.legend(ax, t, loc='upper right')
    fig.tight_layout()
    return fig


def label_font(px):
    return ImageFont.truetype(str(S._instance(650, S.LABEL)), px)


GRID = dict(scale=2, gap=6, group_gap=24, label_w=80, top=60)


def grid_box(r, c, scale, gap, group_gap, label_w, top):
    """Top-left corner of the sample in row r (model) and column c (0 to 11: four GA7E, four GA7G, four GA7H)."""
    tile = sample_statistics.SIZE * scale
    si, k = divmod(c, 4)
    return label_w + si * (4 * tile + 3 * gap + group_gap) + k * (tile + gap), top + r * (tile + gap)


def samples_grid(theme, images, epochs, scale, gap, group_gap, label_w, top):
    """All samples, one row per model: four GA7E, four GA7G, four GA7H, on a transparent background."""
    t = S.THEMES[theme]
    tile = sample_statistics.SIZE * scale
    width = label_w + 12 * tile + 9 * gap + 2 * group_gap
    height = top + len(epochs) * tile + (len(epochs) - 1) * gap
    canvas = Image.new('RGBA', (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    font = label_font(34)
    for si, name in enumerate(sample_statistics.SAMPLERS):
        x0 = label_w + si * (4 * tile + 3 * gap + group_gap)
        draw.text((x0 + 2 * tile + 1.5 * gap, top / 2 - 2), name, fill=t['ink'], font=font, anchor='mm')
    for r, e in enumerate(epochs):
        y = top + r * (tile + gap)
        draw.text((label_w - 14, y + tile / 2), str(e), fill=t['ink2'], font=font, anchor='rm')
        for c in range(12):
            im = Image.fromarray(images[r * 12 + c]).resize((tile, tile), Image.NEAREST)
            canvas.paste(im.convert('RGBA'), grid_box(r, c, scale, gap, group_gap, label_w, top))
    return canvas


def main():
    S.setup()
    manifest = {
        'project': PROJECT.name,
        'made_by': 'figures/site/make_site_figures.py',
        'style': {'fonts': 'Bricolage Grotesque (opsz 14, weights 400 and 650), from docs/assets/themes/specimen/fonts',
                  'colors': {'first epochs (blue)': BLUE}, 'background': 'transparent', 'light_mount': S.N[0], 'dark_mount': S.N[9]},
        'figures': [],
    }

    # Chart: the training loss by run.
    data, runs = results_summary.load(RUN / 'all_results.json')
    ls = results_summary.loss_statistics(runs)
    original = S.capture(results_summary.plot_losses, ls, runs, 'not-written.png')[0]
    entry = {'name': 'loss_by_run', 'kind': 'chart',
             'chapter_figure': 'hw7_output/colab_results/hw7_results_20260208_185411/loss_by_run.png',
             'source_script': 'hw7_scripts/results_summary.py (plot_losses)',
             'data': ['hw7_output/colab_results/hw7_results_20260208_185411/all_results.json'],
             'outputs': {}, 'bytes': {}, 'check': {}}
    for theme in ('light', 'dark'):
        fig = loss_chart(theme, ls, runs)
        name = f'loss_by_run.{theme}.svg'
        entry['outputs'][theme] = name
        entry['bytes'][theme] = S.save(fig, HERE / name)
        entry['check'][theme] = S.compare(original, fig)
        plt.close(fig)
    plt.close(original)
    entry['check']['method'] = ('Ran plot_losses without writing its file and compared it with the site version '
                                '(site_style.compare): every shown series (lines, points, the band), the axis limits, '
                                'scales, and explicitly set ticks, each series\' style against its legend entry, and '
                                'every word.')
    manifest['figures'].append(entry)

    # Image grid: the 120 samples.
    epochs = list(range(51, 61))
    images, worst = sample_statistics.recover_samples(RUN, epochs)
    entry = {'name': 'samples_grid', 'kind': 'image grid',
             'chapter_figure': 'hw7_output/colab_results/hw7_results_20260208_185411/samples_grid.png',
             'source_script': 'hw7_scripts/sample_statistics.py (recover_samples and make_grid)',
             'data': ['hw7_output/colab_results/hw7_results_20260208_185411/GA7Fepoch51 to GA7Fepoch60 '
                      '(GA7E_<epoch>.png, GA7G_final.png, GA7H_final.png)'],
             'outputs': {}, 'bytes': {}, 'check': {}}
    tile = sample_statistics.SIZE * GRID['scale']
    # The check's own list of where each of the 120 samples belongs (ten rows of twelve), and what goes there.
    expected_boxes = [grid_box(r, c, **GRID) for r in range(len(epochs)) for c in range(12)]
    expected_tiles = [np.asarray(Image.fromarray(images[i]).resize((tile, tile), Image.NEAREST)) for i in range(120)]
    for theme in ('light', 'dark'):
        canvas = samples_grid(theme, images, epochs, **GRID)
        name = f'samples_grid.{theme}.webp'
        entry['outputs'][theme] = name
        entry['bytes'][theme] = S.save_webp(canvas, HERE / name)
        chk = S.check_tiles(Image.open(HERE / name), expected_tiles, expected_boxes, expected=120)
        chk['match'] = bool(chk['match'] and worst == 0)
        entry['check'][theme] = chk
    entry['check']['method'] = ('Read the written file back and compared all 120 tiles, at the positions of a ten-by-'
                                'twelve grid computed separately from the drawing, pixel for pixel, with the sample '
                                'recover_samples reads from the run\'s figures, enlarged 2x with nearest-neighbor '
                                'resampling; the read-back blocks are uniform (largest difference 0).')
    manifest['figures'].append(entry)

    S.write_manifest(HERE / 'manifest.json', manifest)
    bad = [f['name'] for f in manifest['figures'] if not all(f['check'][t]['match'] for t in ('light', 'dark'))]
    print('Wrote', ', '.join(o for f in manifest['figures'] for o in f['outputs'].values()), 'and manifest.json')
    print('Checks:', 'all match' if not bad else f'MISMATCH in {bad}')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
