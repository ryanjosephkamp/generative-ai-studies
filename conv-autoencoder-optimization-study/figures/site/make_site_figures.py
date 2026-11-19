"""Draw the course site's light and dark versions of this study's six chapter figures, and check them.

Usage (from this folder or anywhere):
    python make_site_figures.py

Writes, next to this script:
    exp1_batch_size.light.svg, .dark.svg          Experiment 1's four bar charts, from the Experiment 1 CSVs
    exp2_epochs.light.svg, .dark.svg              Experiment 2's training loss and per-epoch scores, from its CSVs
    exp3_runs.light.svg, .dark.svg                Experiment 3's sixteen runs, from experiment3_results_*.csv
    exp1_reconstructions.light.webp, .dark.webp   the reconstruction grids, recomposed from the committed figures
    exp2_reconstructions.light.webp, .dark.webp
    idea1_2d_latent_space_visualization.light.webp, .dark.webp
                                                  the run's own scatter of 2-number codes, on a mat
    manifest.json                                 each figure's source, data, outputs, and check

The three charts are drawn from the same data with the same marks, axis limits, scales, and explicitly set ticks as
scripts/make_figures.py; only the colors, type, and label layout follow the site. The check runs the script's own
figure_exp1, figure_exp2, and figure_exp3 (without writing their files) and compares each with its site version
(site_style.compare): every series drawn, the axis limits, scales, and explicitly set ticks, the series' styles, and
every word.

The reconstruction grids need the saved models, which are not in the repository, so their tiles are cut from the
committed figures. figure_reconstructions is run on coded stand-in images (writing only to a temporary folder) to
find each panel, the source pixel behind every figure pixel, and which cell (row, column) of the original's grid each
panel is; the check confirms that this layout matches the committed figure outside the panels and that every panel
is an exact nearest-neighbor enlargement of a 28 x 28 image. After writing, it reads the file back and compares every
cell of the original's grid, at the position a separate geometry function gives it, with that cell's panel, pixel for
pixel. Only the labels and the background change.

The 2-number codes behind the latent-space scatter are not in the repository, so that figure keeps its pixels on a
mat: n0 by day and n1 by night (a white print on the night page), with a 16 px border.
"""
import contextlib
import io
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True   # write nothing outside this folder

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROJECT / 'scripts'))

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402
import make_figures as M  # noqa: E402  (sets its own rcParams on import)

ORIGINAL_RC = plt.rcParams.copy()   # the script's style, used whenever its own functions draw
matplotlib.rcdefaults()
import site_style as S  # noqa: E402

RESULTS = PROJECT / 'results'
FIGURES = RESULTS / 'figures'
INK = {'light': '#285cc2', 'dark': '#9bbeff'}   # Chapter I's ink, by day and by night
# Hues the site's alt texts name, each in the site's ink of that hue: blue is Chapter I's ink, and orange is Chapter
# VIII's, by day raised to chart strength (#ce710d, the same hue as its ink #944f04, which reads as brown at marker
# size).
HUE = {'blue': INK, 'orange': {'light': '#ce710d', 'dark': '#fca864'}}
# The per-batch trace's opacity: pale beside its moving average, at 3:1 or more against the mount.
TRACE_ALPHA = {'light': 0.68, 'dark': 0.5}
THEMES = ('light', 'dark')


def original(fn, *args):
    """Run one of make_figures.py's figure functions in its own style, writing nothing; return its figures."""
    with plt.rc_context(ORIGINAL_RC), contextlib.redirect_stdout(io.StringIO()):
        return S.capture(fn, *args)


def title(ax, t, text):
    ax.set_title(text, loc='left', fontsize=10.5, color=t['ink'], fontfamily=S.LABEL, pad=8)


def suptitle(fig, t, text):
    """The figure's title, top left, as figure text; returns the top of the area left for the axes."""
    h = fig.get_figheight()
    fig.text(0.012, 1 - 0.06 / h, text, ha='left', va='top', fontsize=10.5, color=t['ink'], linespacing=1.3)
    return 1 - (0.06 + 0.2 * (text.count('\n') + 1) + 0.1) / h


# ---- charts ----------------------------------------------------------------------------------------------------

def exp1_chart(theme, summary, logs):
    """make_figures.figure_exp1's first figure, restyled: same bars, limits, explicitly set ticks, and value labels."""
    t, ink = S.THEMES[theme], INK[theme]
    sizes = list(summary.batch_size)
    x = np.arange(len(sizes))
    last100 = [logs[bs][-100:].mean() for bs in sizes]
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 5.0))
    panels = [
        (axes[0, 0], summary.eval_loss.values, 'Test MSE after one epoch', '{:.4f}'),
        (axes[0, 1], np.array(last100), 'Training loss, mean of\nlast 100 batches', '{:.4f}'),
        (axes[1, 0], summary.train_time.values, 'Training time on CPU (s)', '{:.0f}'),
        (axes[1, 1], summary.num_updates.values, 'Parameter updates in the epoch', '{:d}'),
    ]
    for ax, values, text, fmt in panels:
        ax.bar(x, values, width=0.6, color=ink)
        ax.set_xticks(x, [str(s) for s in sizes])
        ax.set_xlabel('Batch size')
        title(ax, t, text)
        for xi, v in zip(x, values):
            ax.annotate(fmt.format(int(v) if fmt == '{:d}' else v), (xi, v), xytext=(0, 3),
                        textcoords='offset points', ha='center', va='bottom', color=t['ink'], fontsize=9.5)
        ax.set_ylim(0, max(values) * 1.15)
        S.style_axes(ax, t)
        ax.tick_params(axis='x', length=0)
    top = suptitle(fig, t, 'Experiment 1: batch size, one epoch, learning rate 1e-4 (course model, CPU)')
    fig.tight_layout(rect=(0, 0, 1, top), h_pad=1.6, w_pad=2.0)
    return fig


def exp2_chart(theme, epochs, log):
    """make_figures.figure_exp2, restyled: same trace, average, epoch lines, points, limits, and explicitly set ticks.

    The alt text names the colors ("blue squares above orange circles"), so training loss stays blue in both
    panels, a pale per-batch trace under a stronger average, and the test MSE stays orange, with circles against
    the squares as a second cue."""
    t = S.THEMES[theme]
    blue, orange = HUE['blue'][theme], HUE['orange'][theme]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 4.1), gridspec_kw={'width_ratios': [1.6, 1]})

    losses = log['loss'].values
    idx, ma = M.moving_average(losses, 50)
    ax1.plot(np.arange(len(losses)), losses, color=blue, alpha=TRACE_ALPHA[theme], linewidth=0.7, label='per batch')
    ax1.plot(idx, ma, color=blue, linewidth=1.8, label='moving average, 50 batches',
             path_effects=[patheffects.withStroke(linewidth=3.4, foreground=t['mount'])])
    for boundary in log.groupby('epoch').size().cumsum().values[:-1]:
        ax1.axvline(boundary, color=t['ink3'], linestyle=(0, (4, 3)), linewidth=0.9)
    M.log_ticks(ax1, [0.01, 0.02, 0.05, 0.1, 0.2, 0.4])
    ax1.set_xlabel('Batch (938 per epoch)')
    ax1.set_ylabel('Training MSE')
    title(ax1, t, 'Training loss over three epochs')
    S.style_axes(ax1, t)

    last100 = log.groupby('epoch')['loss'].apply(lambda s: s.iloc[-100:].mean())
    e = epochs.epoch.values
    ax2.plot(e, epochs.eval_loss.values, color=orange, marker='o', markersize=6.5, linewidth=1.8,
             markeredgecolor=t['mount'], markeredgewidth=1.0, label='test MSE after the epoch', zorder=3)
    ax2.plot(e, last100.loc[e].values, color=blue, marker='s', markersize=6, linewidth=1.6,
             markeredgecolor=t['mount'], markeredgewidth=1.0, label='training loss, last 100 batches', zorder=2)
    for xi, v in zip(e, epochs.eval_loss.values):
        ax2.annotate(f'{v:.4f}', (xi, v), xytext=(0, -15) if xi != e[0] else (-2, 7), textcoords='offset points',
                     ha='center' if xi != e[0] else 'left', color=t['ink'], fontsize=9.5)
    ax2.set_xticks(e)
    ax2.set_xlim(e[0] - 0.25, e[-1] + 0.25)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('MSE')
    title(ax2, t, 'After each epoch')
    lo = min(epochs.eval_loss.min(), last100.min())
    hi = max(epochs.eval_loss.max(), last100.max())
    ax2.set_ylim(lo - 0.15 * (hi - lo) - 0.0005, hi + 0.15 * (hi - lo))
    S.style_axes(ax2, t)
    # One legend under both panels, a column for each: inside, they sat on an epoch line and the epoch-1 points.
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, ncol=2, loc='lower left', bbox_to_anchor=(0.06, 0.0), frameon=False,
               fontsize=9.5, labelcolor=t['ink2'], handlelength=1.8, columnspacing=3.0)
    top = suptitle(fig, t, 'Experiment 2: batch size 64 for three epochs (course model, CPU)')
    fig.tight_layout(rect=(0, 0.12, 1, top), w_pad=1.5)
    return fig


def exp3_chart(theme, table):
    """make_figures.figure_exp3, restyled: same bars, band, mean line, limits, rows, and labels."""
    t, ink = S.THEMES[theme], INK[theme]
    rep_color = t['muted']
    labels_ = M.EXP3_LABELS
    runs = [r for r, _, _, _ in labels_]
    labels = [lab for _, lab, _, _ in labels_]
    groups = [g for _, _, g, _ in labels_]
    is_rep = np.array([rep for _, _, _, rep in labels_])
    mse = table.loc[runs, 'final_eval_loss'].values
    secs = table.loc[runs, 'time_seconds'].values
    rep_vals = mse[is_rep]
    lo, hi, mean = rep_vals.min(), rep_vals.max(), rep_vals.mean()

    y, pos, previous = [], 0.0, None
    for g in groups:
        if previous is not None and g != previous:
            pos += 0.6
        y.append(pos)
        pos += 1.0
        previous = g
    y = np.array(y)
    colors = np.where(is_rep, rep_color, ink)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 6.9), sharey=True, gridspec_kw={'width_ratios': [1.75, 1]})
    ax1.axvspan(lo, hi, color=t['rule'], linewidth=0)
    ax1.axvline(mean, color=t['ink2'], linewidth=0.9)
    ax1.barh(y, mse, height=0.7, color=colors)
    for yi, v in zip(y, mse):
        ax1.annotate(f'{v:.4f}', (v, yi), xytext=(3, 0), textcoords='offset points', va='center', color=t['ink'],
                     fontsize=9.5, zorder=4, bbox={'boxstyle': 'square,pad=0.08', 'fc': t['mount'], 'ec': 'none'})
    ax1.set_xlim(0, mse.max() * 1.15)
    ax1.set_xlabel('Test MSE after one epoch')
    title(ax1, t, 'Test MSE')

    ax2.barh(y, secs, height=0.7, color=colors)
    for yi, v in zip(y, secs):
        ax2.annotate(f'{v:.0f}', (v, yi), xytext=(3, 0), textcoords='offset points',
                     va='center', color=t['ink'], fontsize=9.5)
    ax2.set_xlim(0, secs.max() * 1.18)
    ax2.set_xlabel('Run time (s), including\nperiodic test passes')
    title(ax2, t, 'Run time on an A100')

    ax1.set_yticks(y, labels)
    ax1.invert_yaxis()
    for ax in (ax1, ax2):
        S.style_axes(ax, t, grid='x')
        ax.tick_params(axis='y', length=0, labelsize=9.5, labelcolor=t['ink2'])
    # Group names above the first row of each group, at the left edge of the figure.
    at_left = blended_transform_factory(fig.transFigure, ax1.transData)
    seen = set()
    for yi, g in zip(y, groups):
        if g not in seen:
            seen.add(g)
            ax1.text(0.012, yi - 0.68, g, transform=at_left, fontsize=9.5, fontfamily=S.LABEL, color=t['ink'],
                     va='center', ha='left')

    handles = [plt.Rectangle((0, 0), 1, 1, color=ink),
               plt.Rectangle((0, 0), 1, 1, color=rep_color),
               plt.Rectangle((0, 0), 1, 1, color=t['rule'])]
    fig.legend(handles, ['changed setting', 'replicate (same training settings as the standard run)',
                         f'range of the seven replicates, {lo:.4f} to {hi:.4f} (line: mean {mean:.4f})'],
               loc='lower left', bbox_to_anchor=(0.0, 0.0), ncol=1, frameon=False, fontsize=9.5,
               labelcolor=t['ink2'], handlelength=1.4, handleheight=0.9)
    top = suptitle(fig, t, 'Experiment 3: one epoch per run, batch size 64, configurable model\n'
                           '(latent 16, linear output unless stated)')
    fig.tight_layout(rect=(0, 0.105, 1, top), w_pad=0.6)
    return fig


# ---- reconstruction grids --------------------------------------------------------------------------------------

class _Batch:
    """Stands in for the torch tensor figure_reconstructions takes as its originals: shape and numpy() only."""

    def __init__(self, a):
        self.a, self.shape = a, a.shape

    def numpy(self):
        return self.a


NCOLS = 8   # figures_from_models draws the first eight test images (load_test_images, n=8)


def render_layout(cells, row_labels, fig_title):
    """figure_reconstructions with cell (r, c) showing cells[r, c] (28 x 28 in [0, 1]; row 0 is the test images,
    then one row per model); the PNG as an RGBA array."""
    cells = np.asarray(cells, float)
    rows = [(label, cells[r + 1][:, None].copy()) for r, label in enumerate(row_labels)]
    with tempfile.TemporaryDirectory() as d, plt.rc_context(ORIGINAL_RC), \
            contextlib.redirect_stdout(io.StringIO()):
        out = Path(d) / 'layout.png'
        M.figure_reconstructions(rows, _Batch(cells[0][:, None].copy()), fig_title, str(out))
        return np.asarray(Image.open(out).convert('RGBA'))


def panel_maps(render):
    """Find every image panel the original layout draws and the source pixel behind each of its pixels.

    render(fill) draws the layout with every panel showing the 28 x 28 array `fill`. Panels are the pixels that
    change between fill 0 and fill 1; two coded fills (each column, then each row, at its own gray level) give the
    source column and row of every panel pixel. Returns the blank render, the panel mask, whether a higher value
    draws lighter, and, in reading order, (slice, rows, cols) per panel."""
    from scipy import ndimage
    zero, one = render(np.zeros((28, 28))), render(np.ones((28, 28)))
    panel = (zero != one).any(-1)
    lab, _ = ndimage.label(panel)
    boxes = sorted(ndimage.find_objects(lab), key=lambda s: (s[0].start, s[1].start))
    code = (np.arange(28) + 1) / 29
    by_col = render(np.tile(code, (28, 1)))
    by_row = render(np.tile(code[:, None], (1, 28)))
    rising = int(one[boxes[0]][0, 0, 0]) > int(zero[boxes[0]][0, 0, 0])   # does a higher value draw lighter?
    maps = []
    for s in boxes:
        assert panel[s].all(), 'a panel is not a filled rectangle'
        idx = []
        for coded in (by_row, by_col):
            g = coded[s][..., 0]
            levels = np.unique(g)
            assert len(levels) == 28, 'coded levels collide'
            k = np.searchsorted(levels, g)
            idx.append(k if rising else 27 - k)
        maps.append((s, idx[0], idx[1]))
    return zero, panel, rising, maps


def panel_cells(identity, maps, rising, nrows, ncols):
    """Which cell (row, column) of the original's grid each panel is.

    `identity` is the original's render with cell k = r * ncols + c showing the uniform gray level (k + 1) /
    (nrows * ncols + 1), so the panels' levels, in order, give their cells. Returns one (r, c) per panel, or None
    for a panel whose level is not uniform or not one of the grid's."""
    levels = []
    for s, _, _ in maps:
        g = identity[s][..., 0]
        levels.append(int(g.flat[0]) if (g == g.flat[0]).all() else None)
    distinct = sorted({v for v in levels if v is not None})
    n = nrows * ncols
    cells = []
    for v in levels:
        if v is None or len(distinct) != n:
            cells.append(None)
            continue
        k = distinct.index(v) if rising else n - 1 - distinct.index(v)
        cells.append(divmod(k, ncols))
    return cells


def cut_tiles(figure_png, zero, panel, maps):
    """Cut each panel from the committed figure and check it is an exact nearest-neighbor enlargement."""
    fig = np.asarray(Image.open(figure_png).convert('RGBA'))
    layout_same = fig.shape == zero.shape and bool((fig[~panel] == zero[~panel]).all())
    tiles, exact = [], True
    for s, rr, cc in maps:
        pan = fig[s]
        src = np.zeros((28, 28, 4), np.uint8)
        src[rr, cc] = pan
        covered = np.bincount((rr * 28 + cc).ravel(), minlength=784).min() > 0
        exact &= bool(covered and np.array_equal(src[rr, cc], pan))
        tiles.append(pan.copy())
    return tiles, layout_same, exact


def label_font(px, weight=650):
    return ImageFont.truetype(str(S._instance(weight, S.LABEL if weight == 650 else S.TEXT)), px)


RECON = dict(gap=14, row_gap=18, label_w=196, top=96, pad=14)


def recon_box(r, c, cell, gap, row_gap, label_w, top, pad):
    """Top-left corner of the tile in row r (0 the test images, then one row per model) and column c (test image c);
    `cell` is the (height, width) of the largest tile."""
    return label_w + c * (cell[1] + gap), top + r * (cell[0] + row_gap)


def recon_grid(theme, tiles, row_labels, fig_title, gap, row_gap, label_w, top, pad):
    """The original's grid (one row per model, the eight test images across), on a transparent background; `tiles`
    in reading order.

    The tiles are dark digits on white, as in the original, so the block of tiles sits on white (the tiles' own
    background) with a narrow margin: a white print by night, and next to invisible on the day stock."""
    t = S.THEMES[theme]
    cell = (max(x.shape[0] for x in tiles), max(x.shape[1] for x in tiles))
    nrows = len(row_labels)
    geo = dict(gap=gap, row_gap=row_gap, label_w=label_w, top=top, pad=pad)
    width = label_w + NCOLS * cell[1] + (NCOLS - 1) * gap + pad
    height = top + nrows * cell[0] + (nrows - 1) * row_gap + pad
    canvas = Image.new('RGBA', (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 34), fig_title, fill=t['ink'], font=label_font(31, 400), anchor='lm')
    draw.rectangle((label_w - pad, top - pad, width - 1, height - 1), fill=(255, 255, 255, 255))
    font = label_font(30)
    for r, label in enumerate(row_labels):
        y = recon_box(r, 0, cell, **geo)[1]
        draw.text((label_w - pad - 18, y + cell[0] / 2), label, fill=t['ink2'], font=font, anchor='rm')
    for i, tile in enumerate(tiles):
        canvas.paste(Image.fromarray(tile, 'RGBA'), recon_box(*divmod(i, NCOLS), cell, **geo))
    return canvas


# ---- a figure kept on a mat ------------------------------------------------------------------------------------

MAT = {'light': S.N[0], 'dark': S.N[1]}


def on_mat(src, theme, border):
    im = Image.open(src).convert('RGBA')
    canvas = Image.new('RGBA', (im.width + 2 * border, im.height + 2 * border), MAT[theme])
    canvas.paste(im, (border, border))
    return canvas


def check_mat(path, src, theme, border):
    """The written file is exactly the original plus `border` px on every side, its inner pixels equal the
    original's, and its border is the mat color."""
    back = np.asarray(Image.open(path).convert('RGBA'))
    im = np.asarray(Image.open(src).convert('RGBA'))
    size = back.shape[:2] == (im.shape[0] + 2 * border, im.shape[1] + 2 * border)
    if not size:
        return {'size': [int(back.shape[1]), int(back.shape[0])], 'size_is_original_plus_border': False,
                'match': False}
    inner = np.array_equal(back[border:border + im.shape[0], border:border + im.shape[1]], im)
    rgb = tuple(int(MAT[theme][i:i + 2], 16) for i in (1, 3, 5))
    ring = np.ones(back.shape[:2], bool)
    ring[border:border + im.shape[0], border:border + im.shape[1]] = False
    mat_ok = bool((back[ring][:, :3] == rgb).all() and (back[ring][:, 3] == 255).all())
    return {'size': [int(back.shape[1]), int(back.shape[0])], 'size_is_original_plus_border': True,
            'inner_pixels_match': bool(inner), 'border_is_mat_color': mat_ok, 'match': bool(inner and mat_ok)}


# ---- main ------------------------------------------------------------------------------------------------------

# Which hue marks what, and why: a hue the alt text or caption names stays that hue; elsewhere the chapter ink marks
# the series the text reads.
COLORS = {
    'exp1_batch_size': {'chapter ink': 'every bar',
                        'why': 'the alt text and caption name no color'},
    'exp2_epochs': {'blue': 'training loss: the per-batch trace (68% opacity by day, 50% by night), its moving '
                            'average, and the last-100-batch squares',
                    'orange': 'test MSE circles; by day #ce710d, Chapter VIII\'s orange raised to chart strength '
                              '(its ink, #944f04, reads as brown at marker size)',
                    'why': 'the alt text says "blue squares above orange circles"',
                    'second cue': 'test MSE is circles and training loss squares',
                    'palette': {'light': [HUE['blue']['light'], HUE['orange']['light']],
                                'dark': [HUE['blue']['dark'], HUE['orange']['dark']]}},
    'exp3_runs': {'chapter ink': 'changed settings', 'gray': 'replicates, their range, and the mean line',
                  'why': 'the caption says "Replicates are gray"; no other color word'},
}


def chart_entry(name, script_fn, data, outputs_fn, originals, method):
    entry = {'name': name, 'kind': 'chart', 'chapter_figure': f'results/figures/{name}.png',
             'source_script': f'scripts/make_figures.py ({script_fn})', 'data': data,
             'colors': COLORS[name], 'outputs': {}, 'bytes': {}, 'check': {}}
    for theme in THEMES:
        fig = outputs_fn(theme)
        out = f'{name}.{theme}.svg'
        entry['outputs'][theme] = out
        entry['bytes'][theme] = S.save(fig, HERE / out)
        entry['check'][theme] = S.compare(originals, fig)
        plt.close(fig)
    entry['check']['method'] = method
    return entry


def main():
    S.setup()
    manifest = {
        'project': PROJECT.name,
        'made_by': 'figures/site/make_site_figures.py',
        'style': {'fonts': 'Bricolage Grotesque (opsz 14, weights 400 and 650), from docs/assets/themes/specimen/fonts',
                  'ink': INK, 'named_hues': HUE, 'background': 'transparent', 'light_mount': S.N[0], 'dark_mount': S.N[9],
                  'mat': {'light': MAT['light'], 'dark': MAT['dark'], 'border_px_at_1x': 16}},
        'figures': [],
    }
    exp1, exp2, exp3 = M.EXP1, M.EXP2, M.EXP3

    # The two reconstruction grids (Plates 1 and 2): the test images, then one row per model, eight columns.
    grids = [('exp1_reconstructions', [f'batch {bs}' for bs in (64, 128, 256)],
              'Experiment 1: first eight test images, reconstructed after one epoch', 'one model per batch size'),
             ('exp2_reconstructions', [f'epoch {ep}' for ep in (1, 2, 3)],
              'Experiment 2: first eight test images, reconstructed after each epoch', 'one checkpoint per epoch')]
    for name, row_labels, fig_title, models in grids:
        nrows = 1 + len(row_labels)
        expected = nrows * NCOLS   # the original's grid: 4 rows of 8
        zero, panel, rising, maps = panel_maps(
            lambda fill: render_layout(np.broadcast_to(fill, (nrows, NCOLS, 28, 28)), row_labels, fig_title))
        codes = (np.arange(expected) + 1) / (expected + 1)
        identity = render_layout(codes.reshape(nrows, NCOLS, 1, 1) * np.ones((28, 28)), row_labels, fig_title)
        cells = panel_cells(identity, maps, rising, nrows, NCOLS)
        tiles, layout_same, exact = cut_tiles(FIGURES / f'{name}.png', zero, panel, maps)
        # The check's own list of what goes in each cell of the original's grid, and where the cell goes.
        by_cell = {rc: tile for rc, tile in zip(cells, tiles) if rc is not None}
        order = [(r, c) for r in range(nrows) for c in range(NCOLS) if (r, c) in by_cell]
        expected_tiles = [by_cell[rc] for rc in order]
        cell = (max(x.shape[0] for x in tiles), max(x.shape[1] for x in tiles))
        expected_boxes = [recon_box(r, c, cell, **RECON) for r, c in order]
        sizes = ' and '.join(f'{h} x {w}' for h, w in sorted({x.shape[:2] for x in tiles}))
        blocks = ' or '.join(str(b) for b in sorted({int(b) for _, rr, cc in maps
                                                       for b in np.concatenate([np.bincount(cc[0]),
                                                                                np.bincount(rr[:, 0])])}))
        entry = {'name': name, 'kind': 'image grid', 'chapter_figure': f'results/figures/{name}.png',
                 'source_script': 'scripts/make_figures.py (figure_reconstructions)',
                 'data': [f'results/figures/{name}.png (the committed figure; the tiles are cut from it because the '
                          f'saved models it was drawn from, {models}, and the MNIST test images are not in the '
                          'repository)'],
                 'outputs': {}, 'bytes': {}, 'check': {}}
        for theme in THEMES:
            canvas = recon_grid(theme, tiles, ['original'] + row_labels, fig_title, **RECON)
            out = f'{name}.{theme}.webp'
            entry['outputs'][theme] = out
            entry['bytes'][theme] = S.save_webp(canvas, HERE / out)
            chk = S.check_tiles(Image.open(HERE / out), expected_tiles, expected_boxes, expected=expected)
            entry['check'][theme] = {'layout_matches_committed_figure': layout_same,
                                     'panels_are_nearest_neighbor_enlargements': exact, **chk,
                                     'match': bool(layout_same and exact and chk['match'])}
        entry['check']['method'] = (
            f'Ran figure_reconstructions on coded stand-in images, writing to a temporary folder, to find the '
            f'{len(tiles)} panels ({sizes} px, height x width), the source pixel behind every panel pixel, and '
            'which cell of the original\'s 4 x 8 grid each panel is (each cell drawn at its own gray level); outside '
            'the panels its render equals the committed figure pixel for pixel. Every committed panel is uniform '
            f'within each source pixel\'s block ({blocks} px a side), so it is an exact nearest-neighbor enlargement '
            'of a 28 x 28 image. The panels are pasted unchanged. The written file is read back, and each of the '
            f'{expected} cells, at the position a separate geometry function gives it, is compared with that '
            'cell\'s panel pixel for pixel (site_style.check_tiles, which also requires all 32).')
        manifest['figures'].append(entry)

    # Chart: Experiment 1 (Plate 3).
    summary, logs = M.load_exp1(str(RESULTS))
    fig_exp1 = original(M.figure_exp1, summary, logs, 'not-written')[0]   # its first figure is exp1_batch_size
    manifest['figures'].append(chart_entry(
        'exp1_batch_size', 'figure_exp1', [f'results/{exp1}/experiment1_results_{exp1[5:]}.csv'] +
        [f'results/{exp1}/batch_{bs}/training_log_bs{bs}_{exp1[5:]}.csv' for bs in summary.batch_size],
        lambda theme: exp1_chart(theme, summary, logs), fig_exp1,
        'Ran figure_exp1 without writing its files and compared its first figure (exp1_batch_size) with the site '
        'version (site_style.compare): every bar, the axis limits, scales, and explicitly set ticks, the bars\' '
        'style, and every word.'))

    # Chart: Experiment 2 (Plate 5).
    epochs, log = M.load_exp2(str(RESULTS))
    fig_exp2 = original(M.figure_exp2, epochs, log, 'not-written')[0]
    manifest['figures'].append(chart_entry(
        'exp2_epochs', 'figure_exp2', [f'results/{exp2}/epoch_results_{exp2[5:]}.csv',
                                       f'results/{exp2}/training_log_{exp2[5:]}.csv'],
        lambda theme: exp2_chart(theme, epochs, log), fig_exp2,
        'Ran figure_exp2 without writing its file and compared it with the site version (site_style.compare): '
        'every series it draws (the per-batch trace, the moving average, the two epoch lines, and both per-epoch '
        'lines), the axis limits, scales, and explicitly set ticks, each series\' style against its legend entry, '
        'and every word.'))

    # Chart: Experiment 3 (Plate 6).
    table = M.load_exp3(str(RESULTS))
    fig_exp3 = original(M.figure_exp3, table, 'not-written')[0]
    manifest['figures'].append(chart_entry(
        'exp3_runs', 'figure_exp3', [f'results/{exp3}/experiment3_results_{exp3[5:]}.csv'],
        lambda theme: exp3_chart(theme, table), fig_exp3,
        'Ran figure_exp3 without writing its file and compared it with the site version (site_style.compare): '
        'every bar, the replicate band, and the mean line, the axis limits, scales, and explicitly set ticks, '
        'that each original style maps to one site style (changed settings and replicates stay apart), and '
        'every word.'))
    for f in (fig_exp1, fig_exp2, fig_exp3):
        plt.close(f)

    # Kept on a mat: the 2-number codes (Plate 7).
    name = 'idea1_2d_latent_space_visualization'
    src = RESULTS / exp3 / 'hw4_exp3_figs' / f'{name}.png'
    entry = {'name': name, 'kind': 'chart, no saved data',
             'chapter_figure': f'results/{exp3}/hw4_exp3_figs/{name}.png',
             'source': f'results/{exp3}/hw4_exp3_figs/{name}.png (the committed figure)',
             'source_script': ('not in the repository as such: the Experiment 3 results came from a notebook '
                               'version of scripts/kamp_hw4_3.py that was not saved (see the README), and the '
                               'script\'s save_latent_space_plot draws a similar scatter with a different title, '
                               'resolution, and file name'),
             'data': [],
             'why_on_a_mat': ('The 2-number codes behind the scatter, and a model that would give them, are not in '
                              'the repository, so the scatter cannot be redrawn. The committed figure keeps its '
                              'pixels (100 dpi, so 1x) on a mat.'),
             'outputs': {}, 'bytes': {}, 'check': {}}
    for theme in THEMES:
        out = f'{name}.{theme}.webp'
        entry['outputs'][theme] = out
        entry['bytes'][theme] = S.save_webp(on_mat(src, theme, 16), HERE / out)
        entry['check'][theme] = check_mat(HERE / out, src, theme, 16)
    w, h = Image.open(src).size
    entry['check']['method'] = (f'Read the written file back: it is exactly {w + 32} x {h + 32} px (the original\'s '
                                f'{w} x {h} plus 16 px on every side), the inner {w} x {h} px equal the original PNG '
                                'pixel for pixel, and the border is the mat color.')
    manifest['figures'].append(entry)

    order = ['exp1_reconstructions', 'exp2_reconstructions', 'exp1_batch_size', 'exp2_epochs', 'exp3_runs', name]
    manifest['figures'].sort(key=lambda f: order.index(f['name']))
    S.write_manifest(HERE / 'manifest.json', manifest)
    bad = [f['name'] for f in manifest['figures'] if not all(f['check'][t]['match'] for t in THEMES)]
    print('Wrote', ', '.join(o for f in manifest['figures'] for o in f['outputs'].values()), 'and manifest.json')
    print('Checks:', 'all match' if not bad else f'MISMATCH in {bad}')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
