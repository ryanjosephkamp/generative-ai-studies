"""Draw the course site's light and dark versions of this study's seven chapter figures, and check them.

Usage (from this folder or anywhere):
    python make_site_figures.py

Writes, next to this script:
    heatmap_saturation_pct.{light,dark}.svg         the grid's clipped share, from the February run's metrics.csv
    assignment_comparison.{light,dark}.webp         the assignment's three cases, from the panels of its figure
    spacing_low_steps_laion.{light,dark}.svg        LAION score at 1 to 10 steps by scheduler and spacing
    fox_low_steps.{light,dark}.webp                 the fox at 1 to 3 steps in each arm, from the kept images
    calibrated_curves_to_50_steps.{light,dark}.svg  similarity to the 50-step image, every pair, by guidance
    flower_guidance_steps.{light,dark}.webp         the flower at four guidance values and four step counts
    score_vs_guidance_laion.{light,dark}.svg        LAION score at 50 steps by guidance, one line per prompt
    manifest.json                                   each figure's source, data, outputs, and check

Charts. The four charts are drawn from the committed tables with the same data, marks, axis limits and scales, and
explicitly set ticks as their plotting functions (sd_analysis.generate_heatmaps and convergence_analysis.figures);
the colors, type, and label layout follow the site. The three convergence charts read the tables that
convergence_analysis.py saved in hw9_results_convergence/analysis/. calibrated_curves_to_50_steps keeps its three rows
by eight columns and is drawn 10 inches wide, for the site's wide figure track. Each colored series keeps the hue of
the original (and the one its alt text or caption names), in the site's ink of that hue, with a marker, line style, or
hatch as a second cue. Each check runs the study's own plotting function on the same tables without writing its files,
confirms that its figure redraws the committed PNG pixel for pixel, and compares it with the site version
(site_style.compare): every shown series, the axis limits and scales, explicitly set ticks, the heat map's colormap,
color limits, and extent, each series' style against its legend entry, and every word.

Image grids. The three grids are recomposed on a transparent background with the site's labels, in the layout and with
the label words of their originals; every tile keeps its pixels. The fox and flower grids use the kept 512 x 512 images
in hw9_results_convergence/run/images/. The assignment comparison's twelve images are not in the repository, so its
tiles are the panels of its committed figure, cut exactly. Each check builds its expected tiles apart from the drawing:
which image belongs in each row and column comes from the paper's figure (fox and flower, read from
paper/sections/results.tex) or from sd_analysis.generate_comparison_grid itself (run on placeholder images of one
color each, it shows where it draws each case and step, and outside those panels it redraws the committed figure pixel
for pixel); each cell's position comes from cell_box(). site_style.check_tiles() then compares every tile pixel for
pixel and checks the count against the original grid's number of cells. A grid is written as lossless WebP when that
is 1.2 MB or less, and otherwise as lossy WebP at quality 90. For a lossy grid, the tiles are checked on the canvas
before encoding, and the file must be byte for byte the quality 90 encoding of that canvas (site_style.webp_matches,
which depends on the WebP encoder that Pillow bundles); the lowest tile PSNR of the decoded file is recorded for
information only.
"""
import contextlib
import io
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import PIL
from PIL import Image, ImageDraw, ImageFont, features

sys.dont_write_bytecode = True   # leave no __pycache__ beside the study's scripts
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROJECT / 'hw9_scripts'))

import site_style as S  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import sd_analysis  # noqa: E402
import convergence_analysis as CA  # noqa: E402

GRID_RUN = PROJECT / 'hw9_results_exp_20260226_180954'
ANALYSIS = PROJECT / 'hw9_results_convergence' / 'analysis'
IMAGES = PROJECT / 'hw9_results_convergence' / 'run' / 'images'
ASSIGNMENT_PNG = PROJECT / 'hw9_results_colab_t4' / 'figures' / 'assignment_comparison.png'
PAPER_TEX = PROJECT / 'paper' / 'sections' / 'results.tex'
JUDGES = ['clip', 'laion']

# The site's inks by hue, by day and by night. Each colored series keeps the hue it has in the original. By day, orange
# and amber are Chapter VIII's and VII's hues raised to chart strength (the chapters' own day inks read as brown and
# olive at chart size); by night, they are the chapters' own night inks.
BLUE = {'light': '#285cc2', 'dark': '#9bbeff'}         # Chapter I
TEAL_GREEN = {'light': '#007463', 'dark': '#43d9be'}   # Chapter IV
AMBER = {'light': '#b08505', 'dark': '#e4b750'}        # Chapter VII's hue (night ink); day raised from #7e5e01
ORANGE = {'light': '#ce710d', 'dark': '#fca864'}       # Chapter VIII's hue (night ink); day raised from #944f04
INK = {'light': '#02782e', 'dark': '#80d58d'}          # Chapter V's own ink: it marks no series here

CALIBRATION = {theme: {'median': BLUE[theme], 'seed': ORANGE[theme], 'prompt': TEAL_GREEN[theme]}
               for theme in ('light', 'dark')}
# The 12 gray pair lines, at 3:1 or more against the mounts and the bands they cross; the bands are light tints.
TRACE = {'light': (S.N[8], 0.65), 'dark': (S.N[3], 0.7)}
BAND_ALPHA = {'light': 0.14, 'dark': 0.2}
HATCH = {'pattern': '//', 'alpha': {'light': 0.55, 'dark': 0.5}, 'linewidth': 0.8}   # the other-prompt band

COLORS = {
    'spacing_low_steps_laion': {
        'PNDM': {'ink': BLUE, 'why': 'the original\'s blue; the alt text says "PNDM blue"'},
        'DDIM': {'ink': ORANGE, 'why': 'the original\'s orange; the alt text says "DDIM orange"'},
        'second_cue': 'markers: PNDM circles, DDIM squares; leading solid and trailing dashed, as the alt text says'},
    'calibrated_curves_to_50_steps': {
        'pairs': {'ink': 'gray (the neutral ramp)', 'why': 'the caption says "Gray lines"'},
        'median': {'ink': BLUE, 'why': 'the caption says "blue is their median"'},
        'same prompt, other seed': {'ink': ORANGE, 'why': 'the caption says "(orange)"'},
        'other prompt, same seed': {'ink': TEAL_GREEN, 'why': 'the caption says "(green)"; the site\'s teal green'},
        'second_cue': 'the other-prompt band (green) is hatched and the same-prompt band (orange) is plain, in the '
                      'chart and its legend; the median is the heaviest line'},
    'score_vs_guidance_laion': {
        'Prompt 0': {'ink': BLUE, 'why': 'the original\'s blue'},
        'Prompt 1': {'ink': ORANGE, 'why': 'the original\'s orange (the same as DDIM\'s in the spacing chart)'},
        'Prompt 2': {'ink': TEAL_GREEN, 'why': 'the original\'s green, in the site\'s teal green'},
        'Prompt 3': {'ink': AMBER, 'why': 'the original\'s amber; the alt text says "prompt 3 (amber)"'},
        'second_cue': 'markers: circles, squares, triangles, and diamonds; orange and green also differ by marker '
                      'shape, and prompt 3 is drawn heavier'},
}

LOSSLESS_LIMIT = 1_200_000   # bytes: a grid stays lossless up to 1.2 MB a variant
LOSSY_QUALITY = 90
# The original grids' numbers of cells: the assignment figure's 3 x 4, the paper's fox figure (4 x 3, then 2), and its
# flower figure (4 x 4).
CELLS = {'assignment_comparison': 12, 'fox_low_steps': 14, 'flower_guidance_steps': 16}


def contrast(fg, bg):
    """WCAG contrast ratio of two colors."""
    def lum(c):
        c = np.array(to_rgb(c))
        c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    a, b = sorted((lum(fg), lum(bg)), reverse=True)
    return round(float((a + 0.05) / (b + 0.05)), 2)


# ---- the original figures, drawn by the study's own functions without writing their files ----------------------

def originals():
    """The chapter's four charts as their scripts draw them, from the committed tables, under the scripts' own style."""
    metrics = pd.read_csv(GRID_RUN / 'data' / 'metrics.csv')
    t = {name: pd.read_csv(ANALYSIS / f'{name}.csv')
         for name in ('scores', 'to_50_steps', 'spacing', 'settled_steps', 'calibration_50_steps')}
    figs, redrawn = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        # Each script under its own rcParams (convergence_analysis sets its style globally), restored afterward.
        with plt.rc_context(), contextlib.redirect_stdout(io.StringIO()):
            heat = S.capture(sd_analysis.generate_heatmaps, metrics, tmp)
            figs['heatmap_saturation_pct'] = _one(heat, lambda f: f.axes[0].get_title().startswith('Saturation'))
            redrawn['heatmap_saturation_pct'] = _same_as_committed(
                figs['heatmap_saturation_pct'], GRID_RUN / 'figures' / 'heatmap_saturation_pct.png')
        with plt.rc_context(), contextlib.redirect_stdout(io.StringIO()):
            conv = S.capture(CA.figures, t['scores'], t['to_50_steps'], t['spacing'], t['settled_steps'],
                             t['calibration_50_steps'], tmp, JUDGES)
            figs['spacing_low_steps_laion'] = _one(conv, lambda f: f.axes[0].get_ylabel().startswith(
                'LAION CLIP score at guidance 7.5'))
            figs['calibrated_curves_to_50_steps'] = _one(conv, lambda f: len(f.axes) == 24)
            figs['score_vs_guidance_laion'] = _one(conv, lambda f: f.axes[0].get_xlabel() == 'Guidance (50 steps, PNDM)'
                                                   and f.axes[0].get_ylabel().startswith('LAION'))
            for n in ('spacing_low_steps_laion', 'calibrated_curves_to_50_steps', 'score_vs_guidance_laion'):
                redrawn[n] = _same_as_committed(figs[n], ANALYSIS / 'figures' / f'{n}.png')
    for f in heat + conv:
        if f not in figs.values():
            plt.close(f)
    return figs, redrawn, metrics, t


def _one(figs, test):
    hits = [f for f in figs if test(f)]
    if len(hits) != 1:
        raise SystemExit(f'expected one matching figure, found {len(hits)}')
    return hits[0]


def _render(fig):
    """The figure as its scripts save it (150 dpi, tight), as an RGBA array."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    return np.asarray(Image.open(buf).convert('RGBA'))


def _same_as_committed(fig, path):
    a, b = _render(fig), np.asarray(Image.open(path).convert('RGBA'))
    return bool(a.shape == b.shape and np.array_equal(a, b))


# ---- charts --------------------------------------------------------------------------------------------------------

def heatmap_chart(theme, metrics):
    """sd_analysis.generate_heatmaps for saturation_pct, restyled: same pivot, colormap, extent, and labels."""
    t = S.THEMES[theme]
    pivot = metrics.pivot_table(index='num_inference_steps', columns='guidance_scale', values='saturation_pct',
                                aggfunc='mean')
    fig, ax = plt.subplots(figsize=(6.4, 4.75))
    im = ax.imshow(pivot.values, aspect='auto', origin='lower', cmap='hot', interpolation='nearest',
                   extent=(pivot.columns.min(), pivot.columns.max(), pivot.index.min(), pivot.index.max()))
    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.03)
    cbar.set_label('Saturation Percentage (%)', color=t['ink'], size=10.5)
    cbar.outline.set_edgecolor(t['rule2'])
    cbar.outline.set_linewidth(0.8)
    cbar.ax.tick_params(colors=t['ink2'], labelcolor=t['ink2'], labelsize=9.5, width=0.8, length=3.5)
    ax.set_xlabel('Guidance Scale')
    ax.set_ylabel('Number of Inference Steps')
    ax.set_title('Saturation Percentage (%)\nacross (num_inference_steps, guidance_scale)', color=t['ink'],
                 fontsize=10.5, loc='left', family=S.LABEL, pad=10)
    S.style_axes(ax, t, grid=None)
    for side in ('top', 'right'):   # a hairline frame: the map's black and white cells meet both mounts
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(t['rule2'])
        ax.spines[side].set_linewidth(0.8)
    fig.tight_layout()
    return fig


def _noise_level(scores, name):
    cols = [c for c in scores.columns if c.startswith(f'{name}_p')]
    return scores[scores.arm == 'noise'][cols].stack().median()


def spacing_chart(theme, scores, name='laion'):
    """convergence_analysis.figures' spacing_low_steps chart, restyled: PNDM blue, DDIM orange, as the alt text says."""
    t = S.THEMES[theme]
    color = {'pndm': BLUE[theme], 'ddim': ORANGE[theme]}
    marker = {'pndm': 'o', 'ddim': 's'}
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    g75 = scores[(scores.guidance == 7.5) & (scores.steps <= 10) & (scores.arm != 'noise')]
    for sched in ('pndm', 'ddim'):
        for spacing_name, style in (('leading', '-'), ('trailing', '--')):
            s = g75[g75.arm == f'{sched}-{spacing_name}']
            if len(s):
                m = s.groupby('steps')[f'{name}_score'].median()
                ax.plot(m.index, m.values, linestyle=style, marker=marker[sched], color=color[sched],
                        linewidth=1.6, markersize=4.5, markeredgewidth=0, label=f'{sched.upper()}, {spacing_name}')
    base = _noise_level(scores, name)
    ticks = sorted(g75.steps.unique())
    ax.axhline(base, color=t['ink3'], linestyle=':', linewidth=1.1)
    ax.text(max(ticks), base, 'decoded noise ', va='bottom', ha='right', color=t['ink2'], fontsize=9.5)
    ax.set_xticks(ticks)
    ax.set_xlabel('Steps')
    ax.set_ylabel('LAION CLIP score at guidance 7.5 (median)' if name == 'laion'
                  else 'OpenAI CLIP score at guidance 7.5 (median)')
    S.style_axes(ax, t)
    lg = S.legend(ax, t, loc='center right', handlelength=2.6)
    for h in lg.legend_handles:
        h.set_markersize(4.5)
    fig.tight_layout()
    return fig


def guidance_chart(theme, scores, name='laion'):
    """convergence_analysis.figures' score_vs_guidance chart, restyled: the original's hues (prompt 1 orange, like
    DDIM), with prompt 3 (the teapot) in amber, as the alt text says, and drawn heavier."""
    t = S.THEMES[theme]
    A = scores[scores.arm == CA.REFERENCE_ARM]
    a50 = A[A.steps == CA.REFERENCE_STEPS]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    styles = {0: (BLUE[theme], 'o', 4.5), 1: (ORANGE[theme], 's', 4.3), 2: (TEAL_GREEN[theme], '^', 5.2),
              3: (AMBER[theme], 'D', 4.6)}
    for p in sorted(a50.prompt_index.dropna().unique()):
        m = a50[a50.prompt_index == p].groupby('guidance')[f'{name}_score'].median()
        c, mk, ms = styles[int(p)]
        ax.plot(m.index, m.values, marker=mk, color=c, linewidth=2.0 if int(p) == 3 else 1.3,
                markersize=ms, markeredgewidth=0, label=f'Prompt {int(p)}', zorder=3 if int(p) == 3 else 2)
    ax.set_xlabel('Guidance (50 steps, PNDM)')
    ax.set_ylabel(f'{"LAION" if name == "laion" else "OpenAI"} CLIP score (median over seeds)')
    S.style_axes(ax, t)
    S.legend(ax, t, loc='lower right')
    fig.tight_layout()
    return fig


def _hatched(color, theme):
    """Path effects that draw a patch as usual and then a hatch in `color` over the same outline. (A hatch set on the
    patch itself would take the tint's opacity in SVG and all but vanish.)"""
    hatch = patheffects.PathPatchEffect(facecolor='none', edgecolor=(*to_rgb(color), HATCH['alpha'][theme]),
                                        hatch=HATCH['pattern'], linewidth=0)
    hatch.patch.set_hatch_linewidth(HATCH['linewidth'])
    return [patheffects.Normal(), hatch]


def _band(ax, lo, hi, color, theme, hatched):
    """A calibration band: a light tint of its color, and for the other-prompt band a hatch in the same color."""
    band = ax.axhspan(lo, hi, facecolor=(*to_rgb(color), BAND_ALPHA[theme]), linewidth=0)
    if hatched:
        band.set_path_effects(_hatched(color, theme))
    return band


def _band_line(color, theme):
    """A band's median line: by day, the orange one a shade darker, so it reads at 3:1 against its own band."""
    return '#b5620b' if (theme == 'light' and color == ORANGE['light']) else color


def calibrated_chart(theme, ref, calib):
    """convergence_analysis.figures' calibrated_curves_to_50_steps, restyled, in its own three rows by eight columns.

    Drawn 10 inches wide for the site's wide figure track, with 10.5-point ticks and legend. Same subplots and sharing
    as the original (one x axis for all, one y axis per row), the same explicitly set step ticks, and the same marks:
    the gray pair lines, the blue median, the two calibration bands with their medians, and the dashed threshold."""
    t, c = S.THEMES[theme], CALIBRATION[theme]
    r = ref[ref.arm == CA.REFERENCE_ARM]
    panels = [(f'{n}_cos', CA.CONTENT_THRESHOLD) for n in JUDGES] + [('ssim', CA.PIXEL_THRESHOLD)]
    short = {'clip_cos': 'OpenAI cosine', 'laion_cos': 'LAION cosine', 'ssim': 'SSIM'}
    guid_r = sorted(r.guidance.unique())
    fig, axes = plt.subplots(len(panels), len(guid_r), figsize=(10, 5.9), sharex=True, sharey='row', squeeze=False)
    fig.subplots_adjust(left=0.077, right=0.994, top=0.775, bottom=0.088, hspace=0.32, wspace=0.13)
    kinds = (('same prompt, other seed', c['seed'], False), ('other prompt, same seed', c['prompt'], True))
    trace, trace_alpha = TRACE[theme]
    for col_i, g in enumerate(guid_r):
        cg = calib[calib.guidance == g] if len(calib) else calib
        for row_i, (col, thr) in enumerate(panels):
            ax = axes[row_i, col_i]
            rg = r[r.guidance == g]
            for _, curve in rg.groupby(['prompt_index', 'seed']):
                curve = curve.sort_values('steps')
                ax.plot(curve.steps, curve[col], color=trace, alpha=trace_alpha, linewidth=0.8)
            m = rg.groupby('steps')[col].median()
            ax.plot(m.index, m.values, color=c['median'], linewidth=2.2, solid_capstyle='round')
            for kind, color, hatched in kinds:
                kk = cg[cg.kind == kind] if len(cg) else cg
                if len(kk):
                    _band(ax, kk[col].min(), kk[col].max(), color, theme, hatched)
                    ax.axhline(kk[col].median(), color=_band_line(color, theme), linewidth=1.4)
            ax.axhline(thr, color=t['ink'], linestyle=(0, (3.5, 2.2)), linewidth=0.9)
            CA._log_steps(ax, [s for s in r.steps.unique() if s in (1, 3, 10, 30)] or r.steps.unique())
            S.style_axes(ax, t, grid=None)
            ax.tick_params(length=3, labelsize=10.5, pad=2.5)
            if row_i == 0:
                ax.set_title(f'guidance {g:g}', fontsize=10.5, color=t['ink'], pad=5)
            if col_i == 0:
                ax.set_ylabel(short[col], fontsize=10.5)
            else:
                ax.tick_params(labelleft=False)
            if row_i == len(panels) - 1:
                ax.set_xlabel('Steps', fontsize=10.5, labelpad=2)
            else:
                ax.tick_params(labelbottom=False)
    fig.suptitle('Similarity to the 50-step image, every prompt and seed', x=0.077, y=0.977, ha='left',
                 fontsize=11, color=t['ink'], family=S.LABEL)

    def band_handle(color, hatched):
        patch = Patch(facecolor=(*to_rgb(color), BAND_ALPHA[theme] + 0.08), linewidth=0)
        if hatched:
            patch.set_path_effects(_hatched(color, theme))
        return patch, Line2D([], [], color=_band_line(color, theme), linewidth=1.4)

    handles = [Line2D([], [], color=c['median'], linewidth=2.2), band_handle(c['seed'], False),
               band_handle(c['prompt'], True), Line2D([], [], color=t['ink'], linestyle=(0, (3.5, 2.2)), linewidth=0.9)]
    labels = ['median over prompts and seeds', 'same prompt, other seed at 50 steps (median, range)',
              'other prompt, same seed at 50 steps (median, range)', 'pre-stated threshold']
    fig.legend(handles, labels, loc='upper left', bbox_to_anchor=(0.071, 0.93), ncol=2, frameon=False,
               fontsize=10.5, labelcolor=t['ink2'], handlelength=2.6, handleheight=1.0, columnspacing=1.8,
               handler_map={tuple: HandlerTuple(ndivide=1, pad=0)}, borderaxespad=0, labelspacing=0.4)
    return fig


# ---- image grids: layout and drawing -------------------------------------------------------------------------------

def label_font(px):
    return ImageFont.truetype(str(S._instance(650, S.LABEL)), px)


def grid_layout(bands, columns, font_px, gap=10, band_gap=34, title=None):
    """A grid's measurements: the tile size, the label column's width (from the row labels in the site's font), the
    title and header heights, and which image rows have a header above them.

    `bands` is a list of ('header', {column: text}) and ('row', label, {column: (name, array)}); a row label may have
    a second line after a newline."""
    font, small = label_font(font_px), label_font(round(font_px * 0.84))
    rows = [b for b in bands if b[0] == 'row']
    widths = [f.getlength(line) for b in rows for f, line in zip((font, small), b[1].split('\n')) if line]
    headers_before, k = [], 0
    for b in bands:
        if b[0] == 'header':
            headers_before.append(k)
        else:
            k += 1
    th, tw = next(iter(rows[0][2].values()))[1].shape[:2]
    return {'tile': (tw, th), 'columns': columns, 'rows': len(rows), 'font_px': font_px, 'gap': gap,
            'band_gap': band_gap, 'label_w': int(max(widths, default=0) + font_px * 1.2),
            'header_h': int(font_px * 1.9), 'title_h': int(font_px * 2.0) if title else 0,
            'headers_before': tuple(headers_before), 'title': title}


def cell_box(L, r, c):
    """Top-left corner of the tile in image row r and column c: rows are `gap` apart, or a band gap and a header
    apart where a header sits between them."""
    tw, th = L['tile']
    heads = set(L['headers_before'])
    y = L['title_h'] + r * th + (L['header_h'] if 0 in heads else 0)
    y += sum(L['band_gap'] + L['header_h'] if k in heads else L['gap'] for k in range(1, r + 1))
    return L['label_w'] + c * (tw + L['gap']), y


def compose(theme, bands, L):
    """Lay out the tiles on a transparent background with the site's labels. The tiles keep their pixels."""
    t = S.THEMES[theme]
    font_px = L['font_px']
    font, small = label_font(font_px), label_font(round(font_px * 0.84))
    tw, th = L['tile']
    width = L['label_w'] + L['columns'] * tw + (L['columns'] - 1) * L['gap']
    height = cell_box(L, L['rows'] - 1, 0)[1] + th
    canvas = Image.new('RGBA', (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    if L['title']:
        draw.text((0, font_px * 1.05), L['title'], fill=t['ink'], font=font, anchor='ls')
    r = 0
    for band in bands:
        if band[0] == 'header':
            for col, text in band[1].items():
                x, y = cell_box(L, r, col)
                draw.text((x + tw / 2, y - font_px * 0.55), text, fill=t['ink'], font=font, anchor='ms')
            continue
        _, label, cells = band
        lines = label.split('\n')
        xr, yc = L['label_w'] - font_px * 0.6, cell_box(L, r, 0)[1] + th / 2
        if len(lines) == 1:
            draw.text((xr, yc), lines[0], fill=t['ink2'], font=font, anchor='rm')
        else:
            draw.text((xr, yc - font_px * 0.12), lines[0], fill=t['ink2'], font=font, anchor='rs')
            draw.text((xr, yc + font_px * 0.12), lines[1], fill=t['ink3'], font=small, anchor='ra')
        for col, (name, arr) in cells.items():
            if arr.shape[:2] != (th, tw):
                raise SystemExit(f'{name} is {arr.shape[1]} x {arr.shape[0]}, not {tw} x {th}')
            canvas.paste(Image.fromarray(arr, 'RGB').convert('RGBA'), cell_box(L, r, col))
        r += 1
    return canvas


def kept(name):
    return name, np.asarray(Image.open(IMAGES / name).convert('RGB'))


def fox_bands():
    arms = [('PNDM lead.', 'pndm-leading'), ('PNDM trail.', 'pndm-trailing'),
            ('DDIM lead.', 'ddim-leading'), ('DDIM trail.', 'ddim-trailing')]
    bands = [('header', {0: '1 step', 1: '2 steps', 2: '3 steps'})]
    for label, arm in arms:
        bands.append(('row', label, {k: kept(f'{arm}_p1_s42_g07.5_n{n:03d}.png') for k, n in enumerate((1, 2, 3))}))
    bands.append(('header', {0: 'Decoded noise', 1: 'PNDM lead., 50'}))
    bands.append(('row', '', {0: kept('noise_s42.png'), 1: kept('pndm-leading_p1_s42_g07.5_n050.png')}))
    return bands


def flower_bands():
    bands = [('header', {0: '3', 1: '10', 2: '30', 3: '50 steps'})]
    for g, label in ((0.0, 'Guid. 0'), (2.0, 'Guid. 2'), (7.5, 'Guid. 7.5'), (30.0, 'Guid. 30')):
        bands.append(('row', label, {k: kept(f'pndm-leading_p0_s42_g{g:04.1f}_n{n:03d}.png')
                                     for k, n in enumerate((3, 10, 30, 50))}))
    return bands


def _runs(mask):
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def assignment_panels(min_side=400):
    """Cut the twelve image panels from the committed figure, exactly, and check that each is a whole panel.

    The panels have no frame (sd_analysis hides their spines). On the white figure, long runs of marked rows and
    columns are panels and short ones are text. Each cut must be tight (marked pixels on all four edges), have white
    on every side, overlap no text run, and be the same size as the others."""
    a = np.asarray(Image.open(ASSIGNMENT_PNG).convert('RGBA'))
    if not (a[..., 3] == 255).all():
        raise SystemExit('assignment_comparison.png is not opaque')
    rgb = a[..., :3]
    marked = (rgb != 255).any(-1)
    row_runs = _runs(marked.any(1))
    rows = [r for r in row_runs if r[1] - r[0] >= min_side]
    text_rows = [r for r in row_runs if r[1] - r[0] < min_side]
    band = np.zeros(marked.shape[0], bool)
    for y0, y1 in rows:
        band[y0:y1] = True
    col_runs = _runs(marked[band].any(0))
    cols = [c for c in col_runs if c[1] - c[0] >= min_side]
    text_cols = [c for c in col_runs if c[1] - c[0] < min_side]
    checks, cuts = [], {}
    for i, (y0, y1) in enumerate(rows):
        for j, (x0, x1) in enumerate(cols):
            box = marked[y0:y1, x0:x1]
            tight = box[0].any() and box[-1].any() and box[:, 0].any() and box[:, -1].any()
            ring = np.r_[marked[y0 - 1, x0 - 1:x1 + 1], marked[y1, x0 - 1:x1 + 1],
                         marked[y0 - 1:y1 + 1, x0 - 1], marked[y0 - 1:y1 + 1, x1]]
            no_text = (all(r1 <= y0 or r0 >= y1 for r0, r1 in text_rows)
                       and all(c1 <= x0 or c0 >= x1 for c0, c1 in text_cols))
            checks.append(bool(tight and not ring.any() and no_text))
            cuts[i, j] = (f'panel row {i + 1}, column {j + 1} (x {x0} to {x1}, y {y0} to {y1})',
                          np.ascontiguousarray(rgb[y0:y1, x0:x1]))
    sizes = {c[1].shape for c in cuts.values()}
    whole = len(rows) == 3 and len(cols) == 4 and all(checks) and len(sizes) == 1
    return cuts, {'panels': len(cuts), 'panel_px': f'{cols[0][1] - cols[0][0]} x {rows[0][1] - rows[0][0]}',
                  'rows_y': [list(map(int, r)) for r in rows], 'columns_x': [list(map(int, c)) for c in cols],
                  'whole_panels': bool(whole)}


def assignment_bands(cuts):
    heads = ['First Step', 'Middle Step', 'Last Step', 'Final Image']
    labels = ['Baseline\n(steps=30, g=7.5)', 'Reduced Steps\n(steps=10, g=7.5)', 'No Guidance\n(steps=30, g=0.0)']
    bands = [('header', dict(enumerate(heads)))]
    for i, label in enumerate(labels):
        bands.append(('row', label, {j: cuts[i, j] for j in range(4)}))
    return bands


# ---- image grids: the expected tiles, built apart from the drawing -------------------------------------------------

def tex_cells(label):
    """The image in each row and column of the paper's figure `label`, read from its tabular in results.tex: a list
    of (row, column, path), counting only the rows that hold images and the columns after the label column."""
    tex = PAPER_TEX.read_text()
    end = tex.index(f'\\label{{fig:{label}}}')
    start = tex.rindex('\\begin{tabular}', 0, end)
    body = tex[start:tex.index('\\end{tabular}', start)].split('\n', 1)[1]
    cells, r = [], 0
    for row in body.split('\\\\'):
        found = [(c - 1, m.group(1)) for c, cell in enumerate(row.split('&'))
                 for m in [re.search(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', cell)] if m]
        if found:
            cells += [(r, c, path) for c, path in found]
            r += 1
    return cells


# The assignment cases' image folders and the step files, as generate_comparison_grid reads them.
ASSIGNMENT_CASES = ['steps_030_guidance_007.5', 'steps_010_guidance_007.5', 'steps_030_guidance_000.0']
ASSIGNMENT_STEPS = ['step_first.png', 'step_middle.png', 'step_last.png', 'final_hq.png']


def script_cells():
    """Where sd_analysis.generate_comparison_grid draws each case (row) and step (column).

    Runs it on placeholder images, each a solid color of its own, in a temporary folder, without writing its figure,
    and renders that figure as the script saves it. Returns each cell as (row, column, (x0, y0, x1, y1)) in the
    figure's pixels, the script's row labels and column heads, and whether the placeholder figure equals the
    committed figure everywhere outside the panels (so the panels are exactly the image areas)."""
    colors = {(i, j): (16 + 64 * i, 40 + 48 * j, 200) for i in range(len(ASSIGNMENT_CASES))
              for j in range(len(ASSIGNMENT_STEPS))}
    with tempfile.TemporaryDirectory() as tmp:
        for (i, j), color in colors.items():
            folder = Path(tmp) / 'images' / 'individual' / ASSIGNMENT_CASES[i]
            folder.mkdir(parents=True, exist_ok=True)
            Image.new('RGB', (512, 512), color).save(folder / ASSIGNMENT_STEPS[j])
        with plt.rc_context(), contextlib.redirect_stdout(io.StringIO()):
            fig = _one(S.capture(sd_analysis.generate_comparison_grid, tmp, tmp), lambda f: True)
            placeholder = _render(fig)[..., :3]
    axes = np.array(fig.axes).reshape(len(ASSIGNMENT_CASES), len(ASSIGNMENT_STEPS))
    words = {'rows': [ax.get_ylabel() for ax in axes[:, 0]], 'columns': [ax.get_title() for ax in axes[0]],
             'title': fig._suptitle.get_text()}
    plt.close(fig)
    cells, inside = [], np.zeros(placeholder.shape[:2], bool)
    for (i, j), color in colors.items():
        mask = (placeholder == color).all(-1)
        ys, xs = np.nonzero(mask)
        if not len(ys):
            continue
        box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        if mask.sum() != (box[2] - box[0]) * (box[3] - box[1]):
            continue   # not a solid rectangle: leave it out, and the count check fails
        cells.append((i, j, box))
        inside |= mask
    committed = np.asarray(Image.open(ASSIGNMENT_PNG).convert('RGB'))
    same_outside = bool(committed.shape == placeholder.shape
                        and np.array_equal(committed[~inside], placeholder[~inside]))
    return cells, words, same_outside


def expected_tiles(name, L):
    """The tiles the grid must show, built apart from the drawing: (names, arrays, boxes), plus notes for the
    manifest. Each cell's content comes from the original's layout, and its position from cell_box()."""
    if name == 'assignment_comparison':
        cells, words, same_outside = script_cells()
        figure = np.asarray(Image.open(ASSIGNMENT_PNG).convert('RGB'))
        names = [f'row {r + 1}, column {c + 1}' for r, c, _ in cells]
        tiles = [np.ascontiguousarray(figure[y0:y1, x0:x1]) for _, _, (x0, y0, x1, y1) in cells]
        boxes = [cell_box(L, r, c) for r, c, _ in cells]
        return names, tiles, boxes, {'script_words': words, 'script_redraws_figure_outside_panels': same_outside}
    cells = tex_cells({'fox_low_steps': 'fox', 'flower_guidance_steps': 'flower'}[name])
    names = [Path(path).name for _, _, path in cells]
    tiles = [np.asarray(Image.open(PROJECT / path).convert('RGB')) for _, _, path in cells]
    boxes = [cell_box(L, r, c) for r, c, _ in cells]
    return names, tiles, boxes, {'data': [path for _, _, path in cells]}


def _psnr(a, b):
    mse = ((a.astype(float) - b.astype(float)) ** 2).mean()
    return float('inf') if mse == 0 else 10 * np.log10(255 ** 2 / mse)


def lowest_psnr(path, names, tiles, boxes):
    """The decoded file's lowest tile PSNR against its source, and that tile's name (information only)."""
    back = np.asarray(Image.open(path).convert('RGB'))
    ps = [(_psnr(back[y:y + t.shape[0], x:x + t.shape[1]], t), n) for n, t, (x, y) in zip(names, tiles, boxes)]
    return min(ps)


def write_grid(canvas, path):
    """Lossless WebP if that is 1.2 MB or less; otherwise lossy WebP at quality 90. Returns the quality (None for
    lossless) and the lossless size."""
    lossless = S.save_webp(canvas, path)
    if lossless <= LOSSLESS_LIMIT:
        return None, lossless
    S.save_webp(canvas, path, LOSSY_QUALITY)
    return LOSSY_QUALITY, lossless


# ---- main ----------------------------------------------------------------------------------------------------------

def main():
    figs, redrawn, metrics, t = originals()
    cuts, cut_check = assignment_panels()
    grids = {
        'assignment_comparison': (assignment_bands(cuts), 4, 46, 'Assignment Comparison: Effect of Inference Steps '
                                  'and Guidance Scale'),
        'fox_low_steps': (fox_bands(), 3, 38, None),
        'flower_guidance_steps': (flower_bands(), 4, 46, None),
    }
    layouts = {name: grid_layout(bands, columns, font_px, title=title)
               for name, (bands, columns, font_px, title) in grids.items()}
    # Before the site's style is set: the script's placeholder figure must render as the committed one did.
    expected = {name: expected_tiles(name, L) for name, L in layouts.items()}
    S.setup()
    encoder = f'Pillow {PIL.__version__}, libwebp {features.version("webp")}'
    manifest = {
        'project': PROJECT.name,
        'chapter': 'V',
        'made_by': 'figures/site/make_site_figures.py',
        'style': {
            'fonts': 'Bricolage Grotesque (opsz 14, weights 400 and 650), from docs/assets/themes/specimen/fonts',
            'ink': INK,
            'ink_note': 'Chapter V\'s ink marks no series here: each colored series keeps the hue it has in the '
                        'original (and that an alt text or caption names), in the site\'s ink of that hue.',
            'colors': {'blue (Chapter I)': BLUE, 'teal green (Chapter IV)': TEAL_GREEN,
                       'amber (Chapter VII\'s hue)': AMBER, 'orange (Chapter VIII\'s hue)': ORANGE},
            'colors_note': (
                'By day, orange and amber are Chapter VIII\'s and Chapter VII\'s hues raised to chart strength '
                f'({ORANGE["light"]}, {contrast(ORANGE["light"], S.N[0])}:1 on n0, in place of the chapter\'s '
                f'#944f04; {AMBER["light"]}, {contrast(AMBER["light"], S.N[0])}:1, in place of #7e5e01), since the '
                'chapters\' own day inks read as brown and olive at chart size. By night, they are the chapters\' '
                'own inks. Contrast is WCAG, computed by this script.'),
            'background': 'transparent', 'light_mount': S.N[0], 'dark_mount': S.N[9],
            'image_grids': {'lossless_limit_bytes': LOSSLESS_LIMIT, 'lossy_quality': LOSSY_QUALITY,
                            'webp_encoder': encoder},
        },
        'figures': [],
    }
    cv = 'convergence_analysis.figures'
    charts = [
        ('heatmap_saturation_pct', heatmap_chart, (metrics,),
         {'marker': 'Plate 1: heatmap_saturation_pct.png, the clipped share for every setting',
          'chapter_figure': 'hw9_results_exp_20260226_180954/figures/heatmap_saturation_pct.png',
          'source_script': 'hw9_scripts/sd_analysis.py (generate_heatmaps, saturation_pct)',
          'data': ['hw9_results_exp_20260226_180954/data/metrics.csv'],
          'note': 'The colormap (hot) is kept; a hairline frame marks the map\'s edge, whose black and white '
                  'cells would otherwise meet the night and day mounts.'}),
        ('spacing_low_steps_laion', spacing_chart, (t['scores'],),
         {'marker': 'Plate 3: spacing_low_steps_laion.png, LAION score at 1 to 10 steps by scheduler and spacing',
          'chapter_figure': 'hw9_results_convergence/analysis/figures/spacing_low_steps_laion.png',
          'source_script': f'hw9_scripts/convergence_analysis.py ({cv}, spacing_low_steps)',
          'data': ['hw9_results_convergence/analysis/scores.csv'],
          'colors': COLORS['spacing_low_steps_laion'],
          'note': 'As the alt text says: PNDM blue, DDIM orange, leading solid, trailing dashed, and the decoded '
                  'noise dotted (the caption\'s "dotted line").'}),
        ('calibrated_curves_to_50_steps', calibrated_chart, (t['to_50_steps'], t['calibration_50_steps']),
         {'marker': 'Plate 5: calibrated_curves_to_50_steps.png, similarity to the 50-step image (pop-out, wide)',
          'chapter_figure': 'hw9_results_convergence/analysis/figures/calibrated_curves_to_50_steps.png',
          'source_script': f'hw9_scripts/convergence_analysis.py ({cv}, calibrated_curves_to_50_steps)',
          'data': ['hw9_results_convergence/analysis/to_50_steps.csv',
                   'hw9_results_convergence/analysis/calibration_50_steps.csv'],
          'colors': COLORS['calibrated_curves_to_50_steps'],
          'note': 'The original\'s three rows (measures) by eight columns (guidance), drawn 10 inches wide for the '
                  'site\'s wide figure track, with 10.5-point tick labels and legend. The 12 gray pair lines are '
                  f'{TRACE["light"][0]} at {TRACE["light"][1]:g} opacity by day and {TRACE["dark"][0]} at '
                  f'{TRACE["dark"][1]:g} by night; the bands are tints at {BAND_ALPHA["light"]:g} and '
                  f'{BAND_ALPHA["dark"]:g} opacity, and the other-prompt band also has a hatch in its color, drawn '
                  'over the same band.'}),
        ('score_vs_guidance_laion', guidance_chart, (t['scores'],),
         {'marker': 'Plate 7: score_vs_guidance_laion.png, LAION score at 50 steps by guidance, one line per prompt',
          'chapter_figure': 'hw9_results_convergence/analysis/figures/score_vs_guidance_laion.png',
          'source_script': f'hw9_scripts/convergence_analysis.py ({cv}, score_vs_guidance)',
          'data': ['hw9_results_convergence/analysis/scores.csv'],
          'colors': COLORS['score_vs_guidance_laion'],
          'note': 'Prompt 3 (the teapot) is amber, as the alt text says, and drawn heavier; prompts 0 to 2 keep the '
                  'original\'s blue, orange, and green.'}),
    ]
    entries = {}
    for name, draw, args, meta in charts:
        original = figs[name]
        entry = {'name': name, 'kind': 'chart', **{k: v for k, v in meta.items() if k != 'note'},
                 'outputs': {}, 'bytes': {}, 'check': {}}
        for theme in ('light', 'dark'):
            fig = draw(theme, *args)
            out = f'{name}.{theme}.svg'
            entry['outputs'][theme] = out
            entry['bytes'][theme] = S.save(fig, HERE / out)
            entry['check'][theme] = S.compare(original, fig)
            plt.close(fig)
        plt.close(original)
        entry['check']['original_redraws_committed_png'] = redrawn[name]
        entry['check']['light']['match'] = entry['check']['light']['match'] and redrawn[name]
        entry['check']['dark']['match'] = entry['check']['dark']['match'] and redrawn[name]
        mapped = ' the colormap, color limits, and extent,' if name == 'heatmap_saturation_pct' else ''
        entry['check']['method'] = (
            f'Ran {meta["source_script"].split("(")[1].split(",")[0]} on the committed tables without writing its '
            'files; its figure, saved as the script saves it, equals the committed PNG pixel for pixel. Compared it '
            'with the site version (site_style.compare): every shown series, the axis limits and scales, explicitly '
            f'set ticks,{mapped} each series\' style against its legend entry, and every word.')
        entry['note'] = meta['note']
        entries[name] = entry

    sources = {
        'assignment_comparison': (
            'sd_analysis.generate_comparison_grid itself: run on placeholder images of one color each, it shows the '
            'panel where it draws each case (row) and step (column), and outside those panels it redraws the '
            'committed figure pixel for pixel, with the same row labels, column heads, and title as the site '
            'version. Each expected tile is the committed figure\'s pixels in its panel'),
        'fox_low_steps': 'the paper\'s figure (fig:fox in paper/sections/results.tex), read from its tabular row by row',
        'flower_guidance_steps': ('the paper\'s figure (fig:flower in paper/sections/results.tex), read from its '
                                  'tabular row by row'),
    }
    meta = {
        'assignment_comparison': {
            'marker': 'Plate 2: assignment_comparison.png, the assignment\'s three cases',
            'chapter_figure': 'hw9_results_colab_t4/figures/assignment_comparison.png',
            'source_script': 'hw9_scripts/sd_analysis.py (generate_comparison_grid): its committed figure\'s panels',
            'data': ['hw9_results_colab_t4/figures/assignment_comparison.png'],
            'cut_check': cut_check,
            'note': 'The twelve decoded images are not in the repository, so the tiles are the figure\'s own panels '
                    '(512-pixel images drawn at 486 x 485 pixels), cut exactly, with no frame to cut inside. The '
                    'layout (3 rows by 4 columns), the title, the column heads, and the row labels are the '
                    'figure\'s, word for word.'},
        'fox_low_steps': {
            'marker': 'Plate 4: a 4 x 3 grid of kept images, the fox at 1 to 3 steps in each arm, with the decoded '
                      'noise and the 50-step image',
            'chapter_figure': None,
            'paper_figure': {'tex': 'paper/sections/results.tex', 'label': 'fig:fox'},
            'source_script': None},
        'flower_guidance_steps': {
            'marker': 'Plate 6: a 4 x 4 grid of kept images, the flower at guidance 0, 2, 7.5, and 30 and 3, 10, 30, '
                      'and 50 steps',
            'chapter_figure': None,
            'paper_figure': {'tex': 'paper/sections/results.tex', 'label': 'fig:flower'},
            'source_script': None},
    }
    for name, (bands, columns, font_px, title) in grids.items():
        L = layouts[name]
        names, tiles, boxes, notes = expected[name]
        entry = {'name': name, 'kind': 'image grid', **meta[name], 'outputs': {}, 'bytes': {}, 'check': {}}
        if 'data' in notes:
            entry['data'] = notes['data']
        n = CELLS[name]
        extra_ok = True
        if name == 'assignment_comparison':
            words = notes['script_words']
            heads = [b for b in bands if b[0] == 'header'][0][1]
            labels_ok = (words['rows'] == [b[1] for b in bands if b[0] == 'row']
                         and words['columns'] == [heads[k] for k in sorted(heads)] and words['title'] == title)
            entry['check']['script_redraws_figure_outside_panels'] = notes['script_redraws_figure_outside_panels']
            entry['check']['labels_are_the_scripts'] = bool(labels_ok)
            extra_ok = bool(cut_check['whole_panels'] and notes['script_redraws_figure_outside_panels'] and labels_ok)
        for theme in ('light', 'dark'):
            canvas = compose(theme, bands, L)
            before = S.check_tiles(canvas, tiles, boxes, expected=n)
            out = f'{name}.{theme}.webp'
            quality, lossless_bytes = write_grid(canvas, HERE / out)
            entry['outputs'][theme] = out
            entry['bytes'][theme] = (HERE / out).stat().st_size
            chk = {'tiles': before['tiles'], 'expected': n, 'tiles_exact_before_encoding': before['match'],
                   'lossless_bytes': lossless_bytes}
            if quality is None:
                after = S.check_tiles(Image.open(HERE / out), tiles, boxes, expected=n)
                chk.update(encoding='lossless WebP', tiles_exact_in_file=after['match'])
                file_ok = after['match']
            else:
                file_ok = S.webp_matches(canvas, HERE / out, quality)
                low, low_name = lowest_psnr(HERE / out, names, tiles, boxes)
                chk.update(encoding=f'lossy WebP, quality {quality}', file_is_encoding_of_checked_canvas=file_ok,
                           lowest_tile_psnr_db=round(low, 2), lowest_tile=low_name)
            chk['match'] = bool(before['match'] and file_ok and extra_ok)
            if not before['match']:
                chk['mismatched_tiles'] = before.get('mismatched')
            entry['check'][theme] = chk
        lossy = all(entry['check'][th]['encoding'].startswith('lossy') for th in ('light', 'dark'))
        entry['check']['method'] = (
            ('Lossy WebP at quality 90; the tiles are exact before encoding. ' if lossy else 'Lossless WebP. ')
            + 'The expected tiles are built apart from the drawing, each cell\'s position from cell_box() and its '
            f'content from {sources[name]}. site_style.check_tiles compared all {n} tiles pixel for pixel '
            + ('on the canvas before encoding, against the original grid\'s ' if lossy else 'in the file read back, '
               'against the original grid\'s ')
            + f'{n} cells. '
            + (f'The written file is byte for byte the quality 90 encoding of that canvas (site_style.webp_matches, '
               f'with {encoder}). The lowest tile PSNR of the decoded file is recorded for information only. '
               if lossy else '')
            + 'The tiles are at their own size, not resampled.')
        entries[name] = entry

    order = ['heatmap_saturation_pct', 'assignment_comparison', 'spacing_low_steps_laion', 'fox_low_steps',
             'calibrated_curves_to_50_steps', 'flower_guidance_steps', 'score_vs_guidance_laion']
    manifest['figures'] = [entries[n] for n in order]
    S.write_manifest(HERE / 'manifest.json', manifest)
    bad = [f['name'] for f in manifest['figures'] if not all(f['check'][th]['match'] for th in ('light', 'dark'))]
    print('Wrote', ', '.join(o for f in manifest['figures'] for o in f['outputs'].values()), 'and manifest.json')
    print('Checks:', 'all match' if not bad else f'MISMATCH in {bad}')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
