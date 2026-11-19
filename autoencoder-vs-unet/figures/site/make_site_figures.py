"""Draw the course site's light and dark versions of this study's four chapter figures, and check them.

Usage (from this folder or anywhere):
    python make_site_figures.py

Writes, next to this script:
    reconstructions_saved_models.light.webp, .dark.webp    the first eight test digits through the saved models
    reconstructions_unet_variants.light.webp, .dark.webp   the same digits through the UNet variants (seed 42)
    generator_unet_variants.light.webp, .dark.webp         the 5-step generator's samples from each UNet
    latent_space_comparison.light.webp, .dark.webp         the latent-space chart as drawn, on a mat
    manifest.json                                          each figure's source, data, outputs, and check

The three digit grids are the figures unet_study_figures.py draws with image_rows: each 32 x 32 image is shown with
nearest-neighbor enlargement (about 3.57x, so its blocks are 3 or 4 pixels wide). The autoencoder and VAE weights and
the MNIST test images are not in the repository, so the digits are read back from the committed figures: every tile
is split into its 32 x 32 blocks, and each block must be a single gray level, so the digit is recovered exactly. The
site versions keep the rows, columns, order, title, and row labels, and show each digit at 4x with nearest-neighbor
enlargement on a transparent background; by night, a light hairline outside each tile marks its edge on the dark page.

Checks, on each written file read back:
- every one of the original grid's cells, at the position cell_box gives it, holds its recovered digit enlarged 4x,
  pixel for pixel;
- the digits read from those positions, passed to unet_study_figures.image_rows with the original's title and row
  labels, draw the committed figure again, pixel for pixel;
- for the generator figure, the samples drawn again from the committed weights with unet_study_figures.generate (on
  the CPU, in a few seconds) equal the recovered digits through the figure's gray colormap.

The latent-space chart plots the autoencoder's and VAE's codes of the test images. The codes were never saved, and
the two models' weights are not in the repository, so the chart is kept as drawn: its pixels unchanged on a mat,
light on n0 by day and a white print on n1 by night.
"""
import io
import sys
from pathlib import Path

sys.dont_write_bytecode = True   # write nothing outside this folder

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROJECT / 'hw8_scripts' / 'hw8_implementation'))

import site_style as S  # noqa: E402
import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import unet_study_figures as U  # noqa: E402
from models import BasicUNetNoSkip  # noqa: E402

STUDY = PROJECT / 'hw8_experiments' / 'unet_skip_study_20261111'
ORIGINAL_RUN = PROJECT / 'hw8_experiments' / 'hw8_results_20260210_202355'
INK = {'light': '#06717a', 'dark': '#2ad5e5'}   # Chapter III's ink, by day and by night (no chart here uses it)
MAT = {'light': S.N[0], 'dark': S.N[1]}           # the mat for a figure kept as drawn
MAT_BORDER = 32                                   # 16 px at 1x; these files are drawn for 2x
SIZE, SCALE = 32, 4                               # each digit is 32 x 32, shown at 4x
HAIRLINE = {'light': None, 'dark': S.N[5]}        # by night, a 2 px line outside each tile (5.5:1 on n9, 6.3:1 on n10)
HAIR_PX = 2

# The three grids as unet_study_figures.py draws them: its file, titles, and row labels.
SEED = 42
VARIANT_LABELS = [label for _, _, label in U.VARIANTS]
GRIDS = [
    ('reconstructions_saved_models',
     'Saved models on the first eight test digits (clean input unless labeled)',
     ['Original', 'Autoencoder', 'VAE (mean z)', 'Skip-free UNet', '30% noise input',
      'Skip-free UNet,\nnoisy input']),
    ('reconstructions_unet_variants',
     f'UNet variants (training seed {SEED}) on the first eight test digits, clean input',
     ['Original'] + VARIANT_LABELS + ['Autoencoder']),
    ('generator_unet_variants',
     f'5-step generator from the same uniform noise (UNet variants: training seed {SEED})',
     ['Saved skip-free UNet'] + VARIANT_LABELS),
]


# ---- reading the digits back from a committed figure ----------------------------------------------------------

def _runs(mask):
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        if not v and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def recover_tiles(path, n_rows, n_cols=U.N_SHOW):
    """The 32 x 32 gray digits of an image_rows figure, as uint8, and the largest spread inside any block.

    Tiles are the runs of dark rows and columns. Along each tile column (and each tile row), the pixel positions
    where any tile in it changes value are the block edges: the axes spine's two edges at each end, and the block
    starts between them. A run between edges holds round(length / scale) blocks (the same level throughout, since
    no tile changes inside it). Each tile must give 32 blocks a side, and each block must be a single level.
    """
    a = np.asarray(Image.open(path).convert('RGB')).astype(np.int16)
    if not ((a[..., 0] == a[..., 1]).all() and (a[..., 1] == a[..., 2]).all()):
        raise ValueError(f'{path}: not gray')
    g = a[..., 0]
    dark = g < 250
    cols = [r for r in _runs(dark.mean(0) > 0.3) if r[1] - r[0] > 50]
    rows = [r for r in _runs(dark.mean(1) > 0.3) if r[1] - r[0] > 50]
    if (len(rows), len(cols)) != (n_rows, n_cols):
        raise ValueError(f'{path}: found {len(rows)} x {len(cols)} tiles, expected {n_rows} x {n_cols}')

    def edges(sub, start):
        return np.where((sub[:, 1:] != sub[:, :-1]).any(0))[0] + start + 1

    xs = [edges(np.concatenate([g[r0:r1, c0:c1] for r0, r1 in rows]), c0) for c0, c1 in cols]
    ys = [edges(np.concatenate([g[r0:r1, c0:c1].T for c0, c1 in cols]), r0) for r0, r1 in rows]
    # The scale, from the tile sides where every block start shows: block 1 to block 31 is 30 blocks.
    full = [e for e in xs + ys if len(e) == SIZE + 3]
    scale = float(np.median([(e[-3] - e[2]) / (SIZE - 2) for e in full]))

    def blocks(e):
        inner = e[1:-1]   # the first visible pixel, the block starts, and the first pixel of the far spine
        out = []
        for b0, b1 in zip(inner[:-1], inner[1:]):
            m = max(1, int(round((b1 - b0) / scale)))
            cut = np.round(np.linspace(b0, b1, m + 1)).astype(int)
            out += list(zip(cut[:-1], cut[1:]))
        if len(out) != SIZE:
            raise ValueError(f'{path}: a tile side gave {len(out)} blocks, expected {SIZE}')
        return out

    xb, yb = [blocks(e) for e in xs], [blocks(e) for e in ys]
    tiles = np.zeros((n_rows, n_cols, SIZE, SIZE), np.uint8)
    spread = 0
    for r in range(n_rows):
        for c in range(n_cols):
            for i, (y0, y1) in enumerate(yb[r]):
                for j, (x0, x1) in enumerate(xb[c]):
                    block = g[y0:y1, x0:x1]
                    spread = max(spread, int(block.max() - block.min()))
                    tiles[r, c, i, j] = block[0, 0]
    return tiles, spread, scale


@torch.no_grad()
def generator_tiles():
    """The generator figure's samples drawn again from the committed weights, as gray levels after its colormap."""
    torch.set_num_threads(2)
    models = [U.load(BasicUNetNoSkip(), ORIGINAL_RUN / 'models' / 'UNet_NoSkip.pt')]
    models += [U.load(make(), STUDY / 'units' / f'{prefix}_seed{SEED}' / 'model.pt') for prefix, make, _ in U.VARIANTS]
    arrays = np.stack([U.generate(m)[:8, 0].clamp(0, 1).numpy() for m in models])
    return plt.get_cmap('gray')(arrays, bytes=True)[..., 0]


def redraw_original(digits, title, labels):
    """unet_study_figures.image_rows run on these digits (uint8, rows x 8 x 32 x 32), as RGBA pixels, without
    writing a file. Each gray level v is passed as (v + 0.5) / 256, which the gray colormap maps back to v."""
    rows = [(label, torch.from_numpy(((digits[r].astype(np.float32) + 0.5) / 256)[:, None]))
            for r, label in enumerate(labels)]
    with matplotlib.rc_context():
        matplotlib.rcdefaults()   # the study's figures use matplotlib's defaults, not the site's style
        fig = S.capture(U.image_rows, rows, 'not-written.png', title)[0]
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=150)   # image_rows saves at 150 dpi
        plt.close(fig)
    return np.asarray(Image.open(buf).convert('RGBA'))


# ---- drawing ------------------------------------------------------------------------------------------------------

def font(px, weight=650):
    return ImageFont.truetype(str(S._instance(weight, S.LABEL if weight == 650 else S.TEXT)), px)


def wrap(label, fnt, width):
    """The row label's lines: its own line breaks, then breaks at spaces to keep each line within width."""
    lines = []
    for part in label.split('\n'):
        line = ''
        for word in part.split(' '):
            trial = f'{line} {word}'.strip()
            if line and fnt.getlength(trial) > width:
                lines.append(line)
                line = word
            else:
                line = trial
        lines.append(line)
    return lines


LABEL_PX, LABEL_WRAP, LABEL_GAP = 28, 260, 18
GAP, TOP, PAD = 8, 72, 4   # between tiles; above the first row (the title); right and bottom, for the hairline
TILE = SIZE * SCALE


def label_width():
    """One label column for all three grids, so their digits show at the same size on the page."""
    lab = font(LABEL_PX, 650)
    return int(max(lab.getlength(s) for _, _, labels in GRIDS for lb in labels
                   for s in wrap(lb, lab, LABEL_WRAP))) + LABEL_GAP


def cell_box(r, c, label_w):
    """Top-left corner of the digit in row r and column c."""
    return label_w + c * (TILE + GAP), TOP + r * (TILE + GAP)


def digit_grid(theme, tiles, labels, title, label_w):
    """The digits in the original's rows and columns, each at 4x, with its title and row labels."""
    t = S.THEMES[theme]
    n_rows, n_cols = tiles.shape[:2]
    lab, ttl = font(LABEL_PX, 650), font(LABEL_PX, 400)
    lines = [wrap(lb, lab, LABEL_WRAP) for lb in labels]
    grid_w = n_cols * TILE + (n_cols - 1) * GAP
    width = label_w + grid_w + PAD
    height = TOP + n_rows * TILE + (n_rows - 1) * GAP + PAD
    canvas = Image.new('RGBA', (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.text((label_w + grid_w / 2, TOP / 2 - 6), title, fill=t['ink2'], font=ttl, anchor='mm')
    lead = round(LABEL_PX * 1.18)
    for r in range(n_rows):
        _, y = cell_box(r, 0, label_w)
        y0 = y + TILE / 2 - (len(lines[r]) - 1) * lead / 2
        for k, s in enumerate(lines[r]):
            draw.text((label_w - LABEL_GAP, y0 + k * lead), s, fill=t['ink'], font=lab, anchor='rm')
        for c in range(n_cols):
            x, y = cell_box(r, c, label_w)
            if HAIRLINE[theme]:
                draw.rectangle((x - HAIR_PX, y - HAIR_PX, x + TILE + HAIR_PX - 1, y + TILE + HAIR_PX - 1),
                               outline=HAIRLINE[theme], width=HAIR_PX)
            im = Image.fromarray(tiles[r, c]).resize((TILE, TILE), Image.NEAREST)
            canvas.paste(im.convert('RGBA'), (x, y))
    return canvas


def on_mat(path, theme, border=MAT_BORDER):
    """The original figure's pixels, unchanged, on an opaque mat."""
    src = Image.open(path).convert('RGBA')
    canvas = Image.new('RGBA', (src.width + 2 * border, src.height + 2 * border), MAT[theme])
    canvas.paste(src, (border, border))
    return canvas, src


def mat_check(path, src, theme, border=MAT_BORDER):
    """Read the file back: exactly the original plus the border on each side, the original's pixels inside, and the
    mat's color everywhere else."""
    back = np.asarray(Image.open(path).convert('RGBA'))
    h, w = src.height, src.width
    size = back.shape[:2] == (h + 2 * border, w + 2 * border)
    inside = size and np.array_equal(back[border:border + h, border:border + w], np.asarray(src))
    mask = np.ones(back.shape[:2], bool)
    mask[border:border + h, border:border + w] = False
    color = np.array([int(MAT[theme][i:i + 2], 16) for i in (1, 3, 5)] + [255], np.uint8)
    outside = bool((back[mask] == color).all())
    return {'images': 1, 'size': [int(back.shape[1]), int(back.shape[0])], 'match': bool(size and inside and outside)}


def css_px(path):
    with Image.open(path) as im:
        return [round(im.width / 2), round(im.height / 2)]


def main():
    S.setup()
    manifest = {
        'project': PROJECT.name,
        'made_by': 'figures/site/make_site_figures.py',
        'style': {'fonts': 'Bricolage Grotesque (opsz 14, weights 400 and 650), from docs/assets/themes/specimen/fonts',
                  'ink': INK, 'ink_used': 'no: the four figures are image grids and a chart kept as drawn',
                  'background': 'transparent (digit grids); opaque mat (kept figures)',
                  'tile_hairline': {'light': 'none', 'dark': f'{HAIRLINE["dark"]}, {HAIR_PX} px outside each tile'},
                  'light_mount': S.N[0], 'dark_mount': S.N[9], 'mat': MAT, 'mat_border_px': MAT_BORDER,
                  'density': 'every output is drawn for 2x: css_px is half its pixel size'},
        'figures': [],
    }

    regenerated = generator_tiles()
    label_w = label_width()
    for name, title, labels in GRIDS:
        figure = STUDY / 'figures' / f'{name}.png'
        original = np.asarray(Image.open(figure).convert('RGBA'))
        # The original grid: one row per label, U.N_SHOW digits a row. What goes in each cell comes from the committed
        # figure (its digits, row by row); where each cell goes comes from cell_box.
        n_rows, n_cols = len(labels), U.N_SHOW
        tiles, spread, scale = recover_tiles(figure, n_rows, n_cols)
        cells = [(r, c) for r in range(n_rows) for c in range(n_cols)]
        expected_boxes = [cell_box(r, c, label_w) for r, c in cells]
        expected_tiles = [np.repeat(np.kron(tiles[r, c], np.ones((SCALE, SCALE), np.uint8))[..., None], 3, -1)
                          for r, c in cells]
        entry = {'name': name, 'kind': 'image grid',
                 'chapter_figure': str(figure.relative_to(PROJECT)),
                 'source_script': 'hw8_scripts/hw8_implementation/unet_study_figures.py (image_rows)',
                 'data': [f'{figure.relative_to(PROJECT)} (its {n_rows * n_cols} images, read back from its '
                          f'nearest-neighbor blocks: scale {scale:.4f}, largest spread inside a block {spread})'],
                 'outputs': {}, 'bytes': {}, 'css_px': {}, 'check': {}}
        extra = None
        if name == 'generator_unet_variants':
            weights = [ORIGINAL_RUN / 'models' / 'UNet_NoSkip.pt']
            weights += [STUDY / 'units' / f'{prefix}_seed{SEED}' / 'model.pt' for prefix, _, _ in U.VARIANTS]
            entry['data'] += [f'{w.relative_to(PROJECT)} (weights: the samples drawn again for the check)'
                              for w in weights]
            diff = np.abs(regenerated.astype(int) - tiles.astype(int))
            extra = {'tiles_same_as_redrawn': int((diff.reshape(n_rows * n_cols, -1).max(1) == 0).sum()),
                     'largest_difference': int(diff.max())}
        for theme in ('light', 'dark'):
            out = HERE / f'{name}.{theme}.webp'
            entry['outputs'][theme] = out.name
            entry['bytes'][theme] = S.save_webp(digit_grid(theme, tiles, labels, title, label_w), out)
            entry['css_px'][theme] = css_px(out)
            back = Image.open(out)
            check = S.check_tiles(back, expected_tiles, expected_boxes, expected=n_rows * n_cols)
            ok = check['match'] and spread == 0
            # The digits at the expected positions, through the study's own image_rows, against the committed figure.
            arr = np.asarray(back.convert('RGBA'))
            digits = np.zeros((n_rows, n_cols, SIZE, SIZE), np.uint8)
            for (r, c), (x, y) in zip(cells, expected_boxes):
                digits[r, c] = arr[y:y + TILE:SCALE, x:x + TILE:SCALE, 0]
            redrawn = redraw_original(digits, title, labels)
            same = redrawn.shape == original.shape
            check['image_rows_pixels_differing'] = (int((redrawn != original).any(-1).sum()) if same
                                                    else 'size differs')
            ok = ok and same and check['image_rows_pixels_differing'] == 0
            if extra is not None:
                check.update(extra)
                ok = ok and extra['tiles_same_as_redrawn'] == n_rows * n_cols and extra['largest_difference'] == 0
            check['match'] = bool(ok)
            entry['check'][theme] = check
        method = ('Read each 32 x 32 image back from the committed figure (every one of its blocks a single gray '
                  'level, so the image is exact). Then read the written file back and compared all '
                  f'{n_rows * n_cols} cells of the original {n_rows}-by-{n_cols} grid, at positions computed '
                  'separately from the drawing, pixel for pixel, with their images enlarged 4x with nearest-neighbor '
                  'resampling; and passed the images at those positions, with the original title and row labels, to '
                  'unet_study_figures.image_rows, which drew the committed figure again, pixel for pixel.')
        if extra is not None:
            method += (' Also drew the 40 samples again from the committed weights with unet_study_figures.generate '
                       'on the CPU and compared them, through the gray colormap, with the recovered images.')
        else:
            method += (' The autoencoder and VAE weights and the MNIST test images are not in the repository, so '
                       'these reconstructions are not drawn again here.')
        entry['check']['method'] = method
        manifest['figures'].append(entry)

    # The latent-space chart: no saved data, kept as drawn.
    figure = ORIGINAL_RUN / 'figures' / 'latent_space_comparison.png'
    entry = {'name': 'latent_space_comparison', 'kind': 'chart, no saved data',
             'chapter_figure': str(figure.relative_to(PROJECT)),
             'source_script': 'hw8_scripts/hw8_implementation/kamp_hw8_colab.ipynb (cell 25)',
             'data': [],
             'why': ('The chart plots the 2-value codes of the 10,000 test images from the autoencoder and the VAE '
                     '(means). The notebook computed them in memory and never saved them, and the two models\' '
                     'weights are not in the repository, so the chart is kept as drawn, on a mat.'),
             'outputs': {}, 'bytes': {}, 'css_px': {}, 'check': {}}
    for theme in ('light', 'dark'):
        canvas, src = on_mat(figure, theme)
        out = HERE / f'latent_space_comparison.{theme}.webp'
        entry['outputs'][theme] = out.name
        entry['bytes'][theme] = S.save_webp(canvas, out)
        entry['css_px'][theme] = css_px(out)
        entry['check'][theme] = mat_check(out, src, theme)
    entry['check']['method'] = ('Read the written file back: exactly the original\'s size plus a '
                                f'{MAT_BORDER} px border on each side, the original figure\'s pixels unchanged inside '
                                'it, and the mat\'s color everywhere else.')
    manifest['figures'].append(entry)

    S.write_manifest(HERE / 'manifest.json', manifest)
    bad = [f['name'] for f in manifest['figures'] if not all(f['check'][t]['match'] for t in ('light', 'dark'))]
    print('Wrote', ', '.join(o for f in manifest['figures'] for o in f['outputs'].values()), 'and manifest.json')
    print('Checks:', 'all match' if not bad else f'MISMATCH in {bad}')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
