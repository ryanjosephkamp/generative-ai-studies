"""Draw the course site's light and dark versions of this study's three chapter figures, and check them.

Usage (from this folder or anywhere):
    python make_site_figures.py

Writes, next to this script:
    ga17c_4b_bracket_blend.light.webp, .dark.webp   Compel sweep 4B: the March run above the rerun's blend arm
    ga17c_4c_blend.light.webp, .dark.webp           sweep 4C, blend arm: three styles at three weights, two seeds
    ga17c_4b_and.light.webp, .dark.webp             sweep 4B, the rerun's and arm
    manifest.json                                   each figure's sources, data, outputs, and check

All three are contact sheets that compel_rerun_analysis.py draws (figures): each image resized to 256 x 256 with
bicubic resampling and drawn by matplotlib at 110 dpi, about 150 pixels a side, inside a black axes frame. The
repository keeps only 12 of the 72 images the sheets show, so the panels are taken from the committed sheets: each
panel's interior, inside its frame, with its pixels unchanged. The first figure is the paper's Fig. 1, the March sheet
(ga17c_4b_bracket.png) above the rerun's (ga17c_4b_blend.png), which the chapter's marker asks for.

The site versions keep each sheet's rows, columns, and order, and its title, row labels, and column labels word for
word: the script's figures function is run on a stand-in image (in a temporary folder that is removed, without
writing its files), and its figures give the labels and each panel's axes box. They are set in the site's font on a
transparent background; a "style, seed" row label is set on two lines, style above seed. Every file is lossless WebP.

Checks: each cut panel is a full panel (a black frame line on all four sides, a white gap beyond each, no frame line
inside, and its box within 1.5 pixels of the axes box the script lays out). Each panel's row and column come from
where it sits on the committed sheet, and the sheet must have the rows and columns the script's settings give. The
written file is read back, and every cell of the original grid, at the position cell_xy gives it, must hold its
panel, pixel for pixel.
"""
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True   # write nothing outside this folder

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROJECT / 'hw12_scripts'))

import site_style as S  # noqa: E402
import compel_rerun_analysis as A  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

K = A.K
SHEETS = PROJECT / 'hw12_experiments' / 'exp4_ga17c_compel_rerun' / 'analysis' / 'figures'
INK = {'light': '#5e6b01', 'dark': '#b6c963'}   # Chapter VI's ink, by day and by night (no chart here uses it)
FRAME_MAX = 40                                    # a frame line's pixels are all at most this dark
WHITE_MIN = 250                                   # the gap beyond a frame line is at least this light
PX, GAP, LABEL_GAP, BLOCK_GAP = 28, 8, 18, 56     # label size, gap between tiles, after row labels, between sheets
TITLE_H, COLS_H = 60, 46                          # the title's band and the column labels' band above each sheet
LEAD = round(PX * 1.18)                           # line spacing of a two-line row label

FIGURES = [
    {'name': 'ga17c_4b_bracket_blend', 'sheets': ['ga17c_4b_bracket.png', 'ga17c_4b_blend.png'],
     'shown_as': ('the paper\'s Fig. 1 (paper/sections/compel.tex, fig:blend), which sets ga17c_4b_bracket.png above '
                  'ga17c_4b_blend.png, as the chapter\'s marker asks')},
    {'name': 'ga17c_4c_blend', 'sheets': ['ga17c_4c_blend.png']},
    {'name': 'ga17c_4b_and', 'sheets': ['ga17c_4b_and.png']},
]


def original_grid(sheet):
    """The sheet's rows and columns as compel_rerun_analysis.figures sets them: seeds by weights for 4B, and each
    style's two seeds by weights for 4C."""
    if sheet.startswith('ga17c_4b_'):
        return len(K.SEEDS_2), len(K.COMPEL_4B_CONTENT_WEIGHTS)
    return len(K.COMPEL_STYLE_PROMPTS) * len(K.SEEDS_2), len(K.COMPEL_4C_RATIOS)


# ---- the script's own sheets: labels and axes boxes ------------------------------------------------------------

def script_sheets():
    """Run compel_rerun_analysis.figures on a stand-in image without writing its files: {file name: (figure, dpi)}.

    The stand-in units cover every arm, sweep, weight, style, and seed the sheets show, so the script lays out the
    same grids, with the same labels, as for the real images.
    """
    out = {}
    with tempfile.TemporaryDirectory() as d:
        img = Path(d) / 'stand-in.png'
        Image.new('RGB', (8, 8), (128, 128, 128)).save(img)
        units, logged = [], []
        for arm, dest in (('blend', units), ('and', units), ('bracket', logged)):
            for w1 in K.COMPEL_4B_CONTENT_WEIGHTS:
                for seed in K.SEEDS_2:
                    dest.append({'arm': arm, 'seed': seed, 'weight_content': w1, 'sub_experiment': f'4b_{arm}',
                                 'style_prompt': K.COMPEL_STYLE_PROMPTS[0], 'path': img})
            for style in K.COMPEL_STYLE_PROMPTS:
                for w1, _ in K.COMPEL_4C_RATIOS:
                    for seed in K.SEEDS_2:
                        dest.append({'arm': arm, 'seed': seed, 'weight_content': w1, 'sub_experiment': f'4c_{arm}',
                                     'style_prompt': style, 'path': img})
        original = Figure.savefig
        Figure.savefig = lambda self, path, *a, **k: out.__setitem__(Path(path).name, (self, k.get('dpi')))
        try:
            A.figures(units, logged, Path(d))
        finally:
            Figure.savefig = original
    return out


def layout(fig, dpi):
    """The sheet's title, column labels, row labels, and each axes box in pixels (x0, y0, x1, y1), row by row."""
    fig.set_dpi(dpi)
    FigureCanvasAgg(fig).draw()
    height = fig.get_size_inches()[1] * dpi
    axes = fig.axes
    n_cols = sum(1 for ax in axes if ax.get_title())
    n_rows = len(axes) // n_cols
    boxes = []
    for ax in axes:
        b = ax.get_window_extent()
        boxes.append((b.x0, height - b.y1, b.x1, height - b.y0))
    return {'title': fig._suptitle.get_text(), 'cols': [axes[j].get_title() for j in range(n_cols)],
            'rows': [axes[i * n_cols].get_ylabel() for i in range(n_rows)], 'n_rows': n_rows, 'n_cols': n_cols,
            'boxes': boxes, 'size': (round(fig.get_size_inches()[0] * dpi), round(height))}


# ---- cutting the panels ----------------------------------------------------------------------------------------

def cut_panels(path, lay):
    """Each panel's interior inside its black frame, and whether it is a full panel."""
    rgba = np.asarray(Image.open(path).convert('RGBA'))
    if rgba.shape[1::-1] != lay['size']:
        raise ValueError(f'{path}: {rgba.shape[1::-1]} pixels, the script lays out {lay["size"]}')
    dark = rgba[..., :3].max(-1)       # a pixel's lightest channel
    light = rgba[..., :3].min(-1)      # a pixel's darkest channel
    panels = []
    for x0, y0, x1, y1 in lay['boxes']:
        ys = slice(int(np.ceil(y0)) + 2, int(np.floor(y1)) - 2)
        xs = slice(int(np.ceil(x0)) + 2, int(np.floor(x1)) - 2)

        def frame(candidates, line):
            hits = [c for c in candidates if (line(c) <= FRAME_MAX).all()]
            return hits[0] if len(hits) == 1 else None

        left = frame(range(int(x0) - 1, int(x0) + 3), lambda c: dark[ys, c])
        right = frame(range(int(x1) - 2, int(x1) + 2), lambda c: dark[ys, c])
        top = frame(range(int(y0) - 1, int(y0) + 3), lambda r: dark[r, xs])
        bottom = frame(range(int(y1) - 2, int(y1) + 2), lambda r: dark[r, xs])
        box, full = None, False
        if None not in (left, right, top, bottom):
            box = (left + 1, top + 1, right, bottom)   # the interior: x0, y0, x1, y1 (end exclusive)
            ix0, iy0, ix1, iy1 = box
            frames = (all((dark[top:bottom + 1, c] <= FRAME_MAX).all() for c in (left, right))
                      and all((dark[r, left:right + 1] <= FRAME_MAX).all() for r in (top, bottom)))
            gaps = (all((light[iy0:iy1, c] >= WHITE_MIN).all() for c in (left - 2, right + 2))
                    and all((light[r, ix0:ix1] >= WHITE_MIN).all() for r in (top - 2, bottom + 2)))
            inner = dark[iy0:iy1, ix0:ix1] <= FRAME_MAX
            no_frame_inside = not inner.all(0).any() and not inner.all(1).any()
            near_axes = max(abs(left - x0), abs(right - x1), abs(top - y0), abs(bottom - y1)) <= 1.5
            full = bool(frames and gaps and no_frame_inside and near_axes)
        panels.append({'box': box, 'full': full,
                       'pixels': rgba[box[1]:box[3], box[0]:box[2]].copy() if box else None})
    return panels


def _ranks(values, tol=20):
    """Each value's group index, grouping values that lie within tol of the previous one, in increasing order."""
    groups = []
    for v in sorted(set(values)):
        if groups and v - groups[-1][-1] <= tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [next(i for i, g in enumerate(groups) if v in g) for v in values], len(groups)


def by_cell(panels, sheet):
    """The panels keyed by (row, column), from where each one sits on the committed sheet: its row by the top of its
    frame, its column by the left. The sheet must have exactly the script's rows and columns, one panel in each."""
    n_rows, n_cols = original_grid(sheet)
    rows, found_rows = _ranks([p['box'][1] for p in panels])
    cols, found_cols = _ranks([p['box'][0] for p in panels])
    cells = {(r, c): p for r, c, p in zip(rows, cols, panels)}
    if (found_rows, found_cols) != (n_rows, n_cols) or len(cells) != n_rows * n_cols:
        raise ValueError(f'{sheet}: found {found_rows} x {found_cols} panels, expected {n_rows} x {n_cols}')
    return cells


# ---- drawing ---------------------------------------------------------------------------------------------------

def font(weight):
    return ImageFont.truetype(str(S._instance(weight, S.LABEL if weight == 650 else S.TEXT)), PX)


def row_lines(label):
    """A row label's lines: "vangogh, seed 42" on two lines, style above seed; "seed 42" on one."""
    return label.split(', ')


def geometry(blocks):
    """Where everything goes. blocks: (layout, {(row, column): panel}) per sheet. Returns the label column's width,
    each sheet's top, column lefts and widths, row tops and heights, and the canvas size."""
    lab, reg = font(650), font(400)
    label_w = int(max(lab.getlength(s) for lay, _ in blocks for label in lay['rows'] for s in row_lines(label)))
    label_w += LABEL_GAP
    sheets, y, width = [], 0, 0
    for lay, cells in blocks:
        n_rows, n_cols = lay['n_rows'], lay['n_cols']
        tw = [max(cells[i, j]['pixels'].shape[1] for i in range(n_rows)) for j in range(n_cols)]
        th = [max(cells[i, j]['pixels'].shape[0] for j in range(n_cols)) for i in range(n_rows)]
        grid_w = sum(tw) + GAP * (n_cols - 1)
        title_w = reg.getlength(lay['title'])
        width = max(width, label_w + grid_w, int(np.ceil(label_w + grid_w / 2 + title_w / 2)))
        top = y + TITLE_H + COLS_H
        sheets.append({'y': y, 'xs': [label_w + sum(tw[:j]) + GAP * j for j in range(n_cols)],
                       'ys': [top + sum(th[:i]) + GAP * i for i in range(n_rows)], 'tw': tw, 'th': th,
                       'grid_w': grid_w})
        y = top + sum(th) + GAP * (n_rows - 1) + BLOCK_GAP
    return {'label_w': label_w, 'sheets': sheets, 'size': (width, y - BLOCK_GAP)}


def cell_xy(geo, k, i, j):
    """Top-left corner of the panel in sheet k, row i, column j."""
    return geo['sheets'][k]['xs'][j], geo['sheets'][k]['ys'][i]


def compose(theme, blocks, geo):
    """The sheets one above another, each with its title, column labels, and row labels, on a transparent ground."""
    t = S.THEMES[theme]
    lab, reg = font(650), font(400)
    label_w = geo['label_w']
    canvas = Image.new('RGBA', geo['size'], (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    for k, (lay, cells) in enumerate(blocks):
        g = geo['sheets'][k]
        draw.text((label_w + g['grid_w'] / 2, g['y'] + TITLE_H / 2 - 4), lay['title'], fill=t['ink2'], font=reg,
                  anchor='mm')
        for j, s in enumerate(lay['cols']):
            draw.text((g['xs'][j] + g['tw'][j] / 2, g['y'] + TITLE_H + COLS_H / 2), s, fill=t['ink2'], font=reg,
                      anchor='mm')
        for i, label in enumerate(lay['rows']):
            lines = row_lines(label)
            y0 = g['ys'][i] + g['th'][i] / 2 - (len(lines) - 1) * LEAD / 2
            for n, s in enumerate(lines):
                draw.text((label_w - LABEL_GAP, y0 + n * LEAD), s, fill=t['ink'], font=lab, anchor='rm')
            for j in range(lay['n_cols']):
                canvas.paste(Image.fromarray(cells[i, j]['pixels']), cell_xy(geo, k, i, j))
    return canvas


def main():
    sheets = script_sheets()
    manifest = {
        'project': PROJECT.name,
        'made_by': 'figures/site/make_site_figures.py',
        'style': {'fonts': 'Bricolage Grotesque (opsz 14, weights 400 and 650), from docs/assets/themes/specimen/fonts',
                  'ink': INK, 'ink_used': 'no: the three figures are image grids',
                  'background': 'transparent', 'light_mount': S.N[0], 'dark_mount': S.N[9],
                  'row_labels': 'horizontal, left of the tiles; a "style, seed" label on two lines, style above seed',
                  'density': 'drawn for 2x: css_px is half the pixel size',
                  'format': 'lossless WebP, method 6'},
        'figures': [],
    }
    for fig in FIGURES:
        blocks, full, expected_tiles, cells_k = [], 0, [], []
        for name in fig['sheets']:
            lay = layout(*sheets[name])
            panels = cut_panels(SHEETS / name, lay)
            if not all(p['box'] for p in panels):
                raise ValueError(f'{name}: a panel\'s frame was not found')
            cells = by_cell(panels, name)
            full += sum(p['full'] for p in panels)
            blocks.append((lay, cells))
        geo = geometry(blocks)
        # The check's own list of the original grids' cells, what each holds, and where it goes.
        expected_boxes = []
        for k, name in enumerate(fig['sheets']):
            n_rows, n_cols = original_grid(name)
            for i in range(n_rows):
                for j in range(n_cols):
                    expected_tiles.append(blocks[k][1][i, j]['pixels'])
                    expected_boxes.append(cell_xy(geo, k, i, j))
        n_expected = sum(r * c for r, c in map(original_grid, fig['sheets']))
        sources = [f'hw12_experiments/exp4_ga17c_compel_rerun/analysis/figures/{name}' for name in fig['sheets']]
        entry = {'name': fig['name'], 'kind': 'image grid',
                 'chapter_figure': sources if len(sources) > 1 else sources[0]}
        if 'shown_as' in fig:
            entry['shown_as'] = fig['shown_as']
        entry.update({
            'source_script': 'hw12_scripts/compel_rerun_analysis.py (figures)',
            'data': [f'{src} ({lay["n_rows"]} x {lay["n_cols"]} panels, cut inside their frames)'
                     for src, (lay, _) in zip(sources, blocks)],
            'labels': [{'title': lay['title'], 'columns': lay['cols'], 'rows': lay['rows']} for lay, _ in blocks],
            'format': 'WebP, lossless, method 6', 'outputs': {}, 'bytes': {}, 'css_px': {}, 'check': {}})
        for theme in ('light', 'dark'):
            canvas = compose(theme, blocks, geo)
            out = HERE / f'{fig["name"]}.{theme}.webp'
            entry['outputs'][theme] = out.name
            entry['bytes'][theme] = S.save_webp(canvas, out)
            entry['css_px'][theme] = [round(canvas.width / 2), round(canvas.height / 2)]
            check = S.check_tiles(Image.open(out), expected_tiles, expected_boxes, expected=n_expected)
            check['full_panels'] = full
            check['match'] = bool(check['match'] and full == n_expected)
            entry['check'][theme] = check
        grids = ' and '.join('{}-by-{}'.format(*original_grid(name)) for name in fig['sheets'])
        entry['check']['method'] = (
            'Cut each panel inside its black axes frame and checked it is a full panel: a frame line on all four '
            'sides, a white gap beyond each, no frame line inside, and the frame within 1.5 pixels of the axes box '
            'compel_rerun_analysis.figures lays out. Took each panel\'s row and column from where it sits on the '
            f'committed sheet ({grids}, as the script\'s settings give). Read the written file back and compared all '
            f'{n_expected} cells, at positions computed separately from the drawing, pixel for pixel, with their '
            'panels.')
        manifest['figures'].append(entry)

    S.write_manifest(HERE / 'manifest.json', manifest)
    bad = [f['name'] for f in manifest['figures'] if not all(f['check'][t]['match'] for t in ('light', 'dark'))]
    print('Wrote', ', '.join(o for f in manifest['figures'] for o in f['outputs'].values()), 'and manifest.json')
    print('Checks:', 'all match' if not bad else f'MISMATCH in {bad}')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
