"""Draw the course site's light and dark versions of this study's four chapter figures, and check them.

Usage (from this folder or anywhere):
    python make_site_figures.py

Writes, next to this script:
    filter_examples.light.webp, .dark.webp         three test digits and their seven filtered targets
    error_and_baselines.light.svg, .dark.svg       test MSE per filter beside the three baselines (log scale)
    examples_saved_models.light.webp, .dark.webp   target and model output for the same digits, per filter
    normalized_error.light.svg, .dark.svg          model MSE over the mean-image MSE and over the global variance
    manifest.json                                  each figure's source, data, outputs, and check

The two charts are drawn from full_test/full_test_summary.csv with the same marks, order, axis limits, scales, and
explicitly set ticks as scripts/full_test_figures.py; only the colors, type, mark sizes, and label layout follow the
site. The check runs the script's own error_and_baselines and normalized_error (without writing their files) and
compares each with its site version (site_style.compare): every series drawn, the axis limits, scales, and
explicitly set ticks, the series' styles against their legend entries, and every word.

The two image grids need the MNIST test images, and examples_saved_models also the seven saved models; neither is in
the repository, so the tiles are cut from the committed figures. Each figure's own function in full_test_figures.py
is run with coded stand-in images (writing only to a temporary folder) to find every panel, the source pixel behind
every figure pixel, and which cell (row, column) of the original's grid each panel is; the check confirms that this
layout matches the committed figure outside the panels and that every panel is an exact nearest-neighbor
enlargement of a 28 x 28 image. After writing, it reads the file back and compares every cell of the original's
grid, at the position a separate geometry function gives it, with that cell's panel, pixel for pixel. Only the
labels and the background change, and a hairline outside each tile keeps its edge apart from the page (the black
tiles' by night, the white CONTOUR tiles' by day).
"""
import contextlib
import io
import sys
import tempfile
import types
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
import full_test_figures as F  # noqa: E402  (sets its own rcParams on import)

ORIGINAL_RC = plt.rcParams.copy()   # the script's style, used whenever its own functions draw
matplotlib.rcdefaults()
import site_style as S  # noqa: E402

RUN = 'hw5_results/full_filter_comparison/filter_comparison_20260130_171202'
FIGURES = PROJECT / RUN / 'full_test' / 'figures'
INK = {'light': '#006c93', 'dark': '#60cbff'}   # Chapter II's ink, by day and by night
# Hues the site's alt texts name, each in the site's ink of that hue: blue (Chapter I), orange (VIII), green (V).
# By day the orange is Chapter VIII's hue raised to chart strength (#ce710d): its ink, #944f04, reads as brown at
# marker size.
HUE = {'blue': {'light': '#285cc2', 'dark': '#9bbeff'}, 'orange': {'light': '#ce710d', 'dark': '#fca864'},
       'green': {'light': '#02782e', 'dark': '#80d58d'}}
GRAY = {'light': S.N[6], 'dark': S.N[5]}   # the mean-image triangle, at 3:1 or more against the mount
THEMES = ('light', 'dark')


def original(fn, *args):
    """Run one of full_test_figures.py's figure functions in its own style, writing nothing; return its figure."""
    with plt.rc_context(ORIGINAL_RC):
        return S.capture(fn, *args)[0]


# ---- charts ----------------------------------------------------------------------------------------------------

def error_chart(theme, s):
    """full_test_figures.error_and_baselines, restyled: same rows, markers, values, log axis, and labels.

    The alt text names every color ("blue trained-model dots", "gray mean-image triangle", "orange unchanged-input
    and green fitted markers"), so each keeps its hue in the site's ink of that hue. Orange and green are close for
    red-green color blindness, so their shapes stay apart: a solid diamond and an open square.

    Some values nearly coincide (in SMOOTH, the model and a x input + b; in SHARPEN, EDGE ENHANCE, and FIND EDGES,
    the unchanged input and a x input + b). So the open square is the largest mark and is drawn first, and the
    smaller solid marks sit inside it, each with a ring of the mount color: two marks at one place, not one new
    glyph."""
    t = S.THEMES[theme]
    blue, orange, green = (HUE[h][theme] for h in ('blue', 'orange', 'green'))
    names = sorted(s, key=lambda f: s[f]['model_mse'], reverse=True)
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    ring = dict(markeredgecolor=t['mount'], markeredgewidth=1.0, zorder=3)
    marks = [('model_mse', 'Trained model', dict(color=blue, marker='o', markersize=7, **ring)),
             ('identity_mse', 'Input returned unchanged', dict(color=orange, marker='D', markersize=5.5, **ring)),
             ('affine_input_mse', 'a x input + b (fitted on training images)',
              dict(color=green, marker='s', markersize=11, markerfacecolor='none', markeredgewidth=1.3, zorder=2)),
             ('mean_image_mse', 'Mean filtered training image', dict(color=GRAY[theme], marker='^', markersize=6.5,
                                                                     **ring))]
    for key, label, style in marks:
        ax.plot([s[f][key] for f in names], y, linestyle='none', label=label, **style)
    for i, f in enumerate(names):
        ax.text(s[f]['model_mse'] * 1.12, i + 0.22, f"{s[f]['model_mse']:.4f}", fontsize=9.5, color=t['ink2'])
    ax.set_xscale('log')
    ax.set_yticks(y)
    ax.set_yticklabels([f.replace('_', ' ') for f in names])
    ax.set_xlabel('Test MSE, all 10,000 test images (log scale)')
    S.style_axes(ax, t, grid=None)
    ax.grid(axis='x', which='major', color=t['rule'], linewidth=0.7)
    ax.grid(axis='x', which='minor', color=t['rule'], linewidth=0.4)
    ax.tick_params(axis='y', length=0, labelsize=9.5, labelcolor=t['ink'])
    ax.tick_params(axis='x', which='minor', color=t['rule2'], length=2)
    S.legend(ax, t, loc='upper center', bbox_to_anchor=(0.42, -0.2), ncol=2, columnspacing=2.0, handletextpad=0.4)
    fig.tight_layout()
    return fig


BAR = {'light': S.N[6], 'dark': S.N[5]}   # the dumbbell's bar, at 3:1 or more against the mount


def normalized_chart(theme, s):
    """full_test_figures.normalized_error, restyled: same bars, markers, order, limits, and value labels.

    The alt text names the colors ("an orange diamond ... to a blue dot by a gray bar"), so they stay, in the
    site's inks of those hues and the neutral ramp."""
    t = S.THEMES[theme]
    blue, orange = HUE['blue'][theme], HUE['orange'][theme]
    names = sorted(s, key=lambda f: s[f]['model_over_mean_image'], reverse=True)
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(6.4, 3.7))
    pairs = [('model_over_mean_image', 'Model MSE / mean-image MSE', blue, 'o'),
             ('model_over_global_var', "Model MSE / MSE of one constant gray level (the target's variance over all "
                                       'test pixels)', orange, 'D')]
    for i, f in enumerate(names):
        ax.plot([s[f][pairs[0][0]], s[f][pairs[1][0]]], [i, i], color=BAR[theme], linewidth=1.8, zorder=1,
                solid_capstyle='butt')
    for key, label, color, marker in pairs:
        vals = [s[f][key] for f in names]
        ax.plot(vals, y, linestyle='none', marker=marker, markersize=8 if marker == 'o' else 6, color=color,
                markeredgecolor=t['mount'], markeredgewidth=0.9, label=label, zorder=3)
    for i, f in enumerate(names):
        ax.text(s[f]['model_over_mean_image'] + 0.008, i + 0.2, f"{s[f]['model_over_mean_image']:.3f}",
                fontsize=9.5, color=t['ink2'])
    ax.set_xlim(0, 0.43)
    ax.set_yticks(y)
    ax.set_yticklabels([f.replace('_', ' ') for f in names])
    ax.set_xlabel("Share of the baseline's error left over (lower is better)")
    S.style_axes(ax, t, grid='x')
    ax.tick_params(axis='y', length=0, labelsize=9.5, labelcolor=t['ink'])
    S.legend(ax, t, loc='upper center', bbox_to_anchor=(0.42, -0.2), ncol=1, handletextpad=0.4)
    fig.tight_layout()
    return fig


# ---- image grids -----------------------------------------------------------------------------------------------

class _Model:
    """Stands in for a saved model when only the layout is drawn: loads nothing and returns its input."""

    def __init__(self, *args):
        pass

    def load_state_dict(self, state):
        pass

    def eval(self):
        return self

    def __call__(self, x):
        return x


def render_layout(which, fill_for):
    """Run full_test_figures' own `which` with each panel showing fill_for(ax) (28 x 28 in [0, 1]) for its axes,
    writing into a temporary folder; return the PNG as an RGBA array."""
    blank = np.zeros((max(F.EXAMPLES) + 1, 28, 28), np.uint8)
    gray, load = F.gray, F.torch.load
    saved = sys.modules.get('notebook_model')
    F.gray = lambda ax, img: gray(ax, fill_for(ax))
    F.torch.load = lambda *a, **k: {}
    sys.modules['notebook_model'] = types.SimpleNamespace(AutoEncoder=_Model)
    try:
        with tempfile.TemporaryDirectory() as d, plt.rc_context(ORIGINAL_RC), \
                contextlib.redirect_stdout(io.StringIO()):
            out = Path(d) / 'layout.png'
            if which == 'filter_examples':
                F.filter_examples(blank, out)
            else:
                F.examples_saved_models(blank, Path(d), out)
            return np.asarray(Image.open(out).convert('RGBA'))
    finally:
        F.gray, F.torch.load = gray, load
        if saved is None:
            sys.modules.pop('notebook_model', None)
        else:
            sys.modules['notebook_model'] = saved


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


def cell_codes(nrows, ncols, first_col=0):
    """A fill for each axes of the original's subplot grid: image cell k = r * ncols + c (c counted from the
    grid's column `first_col`) shows the uniform gray level (k + 1) / (nrows * ncols + 1)."""
    def fill_for(ax):
        spec = ax.get_subplotspec()
        k = spec.rowspan.start * ncols + spec.colspan.start - first_col
        return np.full((28, 28), (k + 1) / (nrows * ncols + 1))
    return fill_for


def panel_cells(identity, maps, rising, nrows, ncols):
    """Which cell (row, column) of the original's grid each panel is, from the original's render with every cell
    at its own gray level (cell_codes). Returns one (r, c) per panel, or None for a panel whose level is not
    uniform or not one of the grid's."""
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
    sizes = sorted({t.shape[:2] for t in tiles})
    return tiles, layout_same, exact, sizes


def label_font(px):
    return ImageFont.truetype(str(S._instance(650, S.LABEL)), px)


# A hairline (1 px at 1x) outside each tile. By night most tiles' edges are near black, which barely differs from the
# page; n5 is 5.5:1 against n9 and 6.3:1 against n10. By day CONTOUR's tiles are white, which vanishes on n0; n4 marks
# their edge without weighing on the black tiles.
HAIR, HAIRLINE = 2, {'light': S.N[4], 'dark': S.N[5]}


def grid_layout(cell, nrows, ncols, col_labels, row_labels=None, gap=14, row_gap=14, font_px=28):
    """The grid's geometry: the cell (height, width of the largest tile), the gaps, the row-label column's width, and
    the column titles' height, with a margin for the hairline. Column labels may have two lines; columns open up so
    that no two labels touch."""
    font = label_font(font_px)
    widest = max(font.getlength(line) for label in col_labels for line in label.split('\n'))
    gap = max(gap, int(np.ceil(widest - cell[1] + 22)))
    label_w = int(np.ceil(max(font.getlength(r) for r in row_labels) + 24)) if row_labels else 0
    lines = max(label.count('\n') + 1 for label in col_labels)
    top = int(lines * font_px * 1.2 + 16)
    return dict(cell=cell, nrows=nrows, ncols=ncols, gap=gap, row_gap=row_gap, left=HAIR + label_w, top=top,
                font_px=font_px)


def grid_box(r, c, geo):
    """Top-left corner of the tile in row r and column c of the original's grid."""
    return geo['left'] + c * (geo['cell'][1] + geo['gap']), geo['top'] + r * (geo['cell'][0] + geo['row_gap'])


def grid(theme, tiles, geo, col_labels, row_labels=None):
    """The original's grid of tiles (`tiles` in reading order), in its rows, columns, and order, with the site's
    labels on a transparent background, and a hairline outside each tile; the tiles' pixels are unchanged."""
    t = S.THEMES[theme]
    (th, tw), nrows, ncols = geo['cell'], geo['nrows'], geo['ncols']
    width = geo['left'] + ncols * tw + (ncols - 1) * geo['gap'] + HAIR
    height = geo['top'] + nrows * th + (nrows - 1) * geo['row_gap'] + HAIR
    canvas = Image.new('RGBA', (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    font = label_font(geo['font_px'])
    for c, label in enumerate(col_labels):
        draw.multiline_text((grid_box(0, c, geo)[0] + tw / 2, geo['top'] - 12), label, fill=t['ink'], font=font,
                            anchor='md', align='center', spacing=int(geo['font_px'] * 0.2))
    for r, label in enumerate(row_labels or []):
        y = grid_box(r, 0, geo)[1]
        draw.text((geo['left'] - 20, y + th / 2), label, fill=t['ink2'], font=font, anchor='rm')
    for i, tile in enumerate(tiles):
        x, y = grid_box(*divmod(i, ncols), geo)
        h, w = tile.shape[:2]
        draw.rectangle((x - HAIR, y - HAIR, x + w - 1 + HAIR, y + h - 1 + HAIR), outline=HAIRLINE[theme], width=HAIR)
        canvas.paste(Image.fromarray(tile, 'RGBA'), (x, y))
    return canvas


# ---- main ------------------------------------------------------------------------------------------------------

def grid_entry(name, data_note, nrows, ncols, first_col, col_labels, row_labels=None):
    """One image grid: the original's nrows x ncols image cells (from its subplot grid's column `first_col` on),
    recomposed, written, and checked."""
    expected = nrows * ncols
    zero, panel, rising, maps = panel_maps(lambda fill: render_layout(name, lambda ax: fill))
    identity = render_layout(name, cell_codes(nrows, ncols, first_col))
    cells = panel_cells(identity, maps, rising, nrows, ncols)
    tiles, layout_same, exact, sizes = cut_tiles(FIGURES / f'{name}.png', zero, panel, maps)
    geo = grid_layout((max(x.shape[0] for x in tiles), max(x.shape[1] for x in tiles)), nrows, ncols, col_labels,
                      row_labels)
    # The check's own list of what goes in each cell of the original's grid, and where the cell goes.
    by_cell = {rc: tile for rc, tile in zip(cells, tiles) if rc is not None}
    order = [(r, c) for r in range(nrows) for c in range(ncols) if (r, c) in by_cell]
    expected_tiles = [by_cell[rc] for rc in order]
    expected_boxes = [grid_box(r, c, geo) for r, c in order]
    entry = {'name': name, 'kind': 'image grid', 'chapter_figure': f'{RUN}/full_test/figures/{name}.png',
             'source_script': f'scripts/full_test_figures.py ({name})',
             'data': [f'{RUN}/full_test/figures/{name}.png (the committed figure; {data_note})'],
             'outputs': {}, 'bytes': {}, 'check': {}}
    for theme in THEMES:
        canvas = grid(theme, tiles, geo, col_labels, row_labels)
        out = f'{name}.{theme}.webp'
        entry['outputs'][theme] = out
        entry['bytes'][theme] = S.save_webp(canvas, HERE / out)
        chk = S.check_tiles(Image.open(HERE / out), expected_tiles, expected_boxes, expected=expected)
        entry['check'][theme] = {'layout_matches_committed_figure': layout_same,
                                 'panels_are_nearest_neighbor_enlargements': exact, **chk,
                                 'match': bool(layout_same and exact and chk['match'])}
    size_text = ' and '.join(f'{h} x {w}' for h, w in sizes)
    entry['check']['method'] = (
        f'Ran {name} on coded stand-in images, writing to a temporary folder, to find the {len(tiles)} panels '
        f'({size_text} px, height x width), the source pixel behind every panel pixel, and which cell of the '
        f'original\'s {nrows} x {ncols} grid of images each panel is (each cell drawn at its own gray level); outside '
        'the panels its render equals the committed figure pixel for pixel. Every committed panel is uniform within '
        'each source pixel\'s block, so it is an exact nearest-neighbor enlargement of a 28 x 28 image. The panels '
        f'are pasted unchanged. The written file is read back, and each of the {expected} cells, at the position a '
        'separate geometry function gives it, is compared with that cell\'s panel pixel for pixel '
        f'(site_style.check_tiles, which also requires all {expected}).')
    return entry


# Which hue marks what, and why. Every hue here is one the alt text names, so the chapter ink is not used.
ORANGE_NOTE = ('by day #ce710d, Chapter VIII\'s orange raised to chart strength (its ink, #944f04, reads as brown at '
               'marker size)')
COLORS = {
    'error_and_baselines': {
        'blue': 'trained model (circles)', 'orange': f'input returned unchanged (solid diamonds); {ORANGE_NOTE}',
        'green': 'a x input + b (open squares)',
        'gray': f'mean filtered training image (triangles), {GRAY["light"]} by day and {GRAY["dark"]} by night',
        'why': 'the alt text says "blue trained-model dots", "gray mean-image triangle", and "orange '
               'unchanged-input and green fitted markers"',
        'second cue': 'orange and green also differ by marker shape and fill: a solid diamond and an open square',
        'palette': {th: [HUE[h][th] for h in ('blue', 'orange', 'green')] for th in THEMES}},
    'normalized_error': {
        'blue': 'model MSE / mean-image MSE (circles)', 'orange': f'model MSE / global variance (diamonds); '
                                                                  f'{ORANGE_NOTE}',
        'gray': f'the bar joining them, {BAR["light"]} by day and {BAR["dark"]} by night',
        'why': 'the alt text says "an orange diamond on the left to a blue dot by a gray bar"',
        'second cue': 'circles against diamonds',
        'palette': {th: [HUE[h][th] for h in ('blue', 'orange')] for th in THEMES}},
}


def chart_entry(name, original_fig, draw, method):
    entry = {'name': name, 'kind': 'chart', 'chapter_figure': f'{RUN}/full_test/figures/{name}.png',
             'source_script': f'scripts/full_test_figures.py ({name})',
             'data': [f'{RUN}/full_test/full_test_summary.csv'],
             'colors': COLORS[name], 'outputs': {}, 'bytes': {}, 'check': {}}
    for theme in THEMES:
        fig = draw(theme)
        out = f'{name}.{theme}.svg'
        entry['outputs'][theme] = out
        entry['bytes'][theme] = S.save(fig, HERE / out)
        entry['check'][theme] = S.compare(original_fig, fig)
        plt.close(fig)
    entry['check']['method'] = method
    return entry


def main():
    S.setup()
    manifest = {
        'project': PROJECT.name,
        'made_by': 'figures/site/make_site_figures.py',
        'style': {'fonts': 'Bricolage Grotesque (opsz 14, weights 400 and 650), from docs/assets/themes/specimen/fonts',
                  'ink': INK, 'named_hues': HUE, 'background': 'transparent', 'light_mount': S.N[0], 'dark_mount': S.N[9]},
        'figures': [],
    }
    filters = list(F.FILTERS)

    # Plate 1: three test digits (rows) and their seven targets (the input, then one column per filter).
    manifest['figures'].append(grid_entry(
        'filter_examples',
        'the tiles are cut from it because the MNIST test images it was drawn from are not in the repository',
        len(F.EXAMPLES), len(filters) + 1, 0, [n.replace('_', '\n') for n in ['Input'] + filters]))

    s = F.read_summary()

    # Plate 2: test MSE and the baselines.
    fig = original(F.error_and_baselines, s, 'not-written.png')
    manifest['figures'].append(chart_entry(
        'error_and_baselines', fig, lambda theme: error_chart(theme, s),
        'Ran error_and_baselines without writing its file and compared it with the site version '
        '(site_style.compare): every series it draws (the four markers per filter), the axis limits, scales, and '
        'explicitly set ticks, each series\' style against its legend entry, and every word.'))
    plt.close(fig)

    # Plate 3: one row per filter; target and model output for each of the three digits. The original's first
    # column holds the filter names, so the images start at its column 1.
    manifest['figures'].append(grid_entry(
        'examples_saved_models',
        'the tiles are cut from it because the seven saved models and the MNIST test images it was drawn from are '
        'not in the repository',
        len(filters), 2 * len(F.EXAMPLES), 1, ['Target', 'Model'] * len(F.EXAMPLES),
        [n.replace('_', ' ') for n in filters]))

    # Plate 4: normalized error.
    fig = original(F.normalized_error, s, 'not-written.png')
    manifest['figures'].append(chart_entry(
        'normalized_error', fig, lambda theme: normalized_chart(theme, s),
        'Ran normalized_error without writing its file and compared it with the site version (site_style.compare): '
        'every series it draws (the seven bars and the two markers per filter), the axis limits, scales, and '
        'explicitly set ticks, each series\' style against its legend entry, and every word.'))
    plt.close(fig)

    S.write_manifest(HERE / 'manifest.json', manifest)
    bad = [f['name'] for f in manifest['figures'] if not all(f['check'][t]['match'] for t in THEMES)]
    print('Wrote', ', '.join(o for f in manifest['figures'] for o in f['outputs'].values()), 'and manifest.json')
    print('Checks:', 'all match' if not bad else f'MISMATCH in {bad}')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
