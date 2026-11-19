"""Light and dark styling for the course site's versions of this study's chapter figures.

The site (`docs/` at the top of the repository) is set in Bricolage Grotesque on a neutral ramp from n0 (stock) to
n10 (ink), with one ink per chapter. This module gives make_site_figures.py:

- the ramp, the two themes, and the site's display face at its label size (opsz 14), made from the site's own font
  file with fontTools;
- save(), which writes a chart as SVG (text as outlines, so no font is needed to view it) or as WebP at 2x, and
  save_webp() and webp_matches() for image grids;
- the checks: compare(), which tests that a site chart draws the same data as the study's own plotting code, with the
  same encoding, explicitly set ticks, and words; and check_tiles(), which tests an image grid's tiles pixel for pixel.

Needs matplotlib, NumPy, Pillow, and fontTools with brotli (to read the WOFF2 font).
"""
import atexit
import hashlib
import io
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.collections import Collection, LineCollection, PolyCollection, QuadMesh
from matplotlib.colors import to_hex, to_rgba
from matplotlib.image import AxesImage
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FixedLocator
from PIL import Image

REPO = Path(__file__).resolve().parents[3]
FONT_FILE = REPO / 'docs' / 'assets' / 'themes' / 'specimen' / 'fonts' / 'bricolage-grotesque.woff2'

N = {0: '#fcfcfa', 1: '#f6f6f2', 2: '#ecece7', 3: '#dcdcd6', 4: '#bdbdb6', 5: '#96968f', 6: '#66665f',
     7: '#50504b', 8: '#363632', 9: '#20201e', 10: '#121211'}

# Day: black ink on stock. Night: the same ramp reversed. Fills are translucent, so they read on any mount.
THEMES = {
    'light': {'ink': N[10], 'ink2': N[7], 'ink3': N[6], 'rule': N[3], 'rule2': N[5], 'muted': N[5],
              'fill': (18 / 255, 18 / 255, 17 / 255, 0.07), 'mount': N[0]},
    'dark': {'ink': N[1], 'ink2': N[4], 'ink3': N[5], 'rule': N[8], 'rule2': N[6], 'muted': N[6],
             'fill': (246 / 255, 246 / 255, 242 / 255, 0.08), 'mount': N[9]},
}

TEXT, LABEL = 'Site Text', 'Site Label'   # Bricolage Grotesque at opsz 14, weights 400 and 650

_FONT_DIR = None


def _instance(weight, family):
    """A static instance of the site's variable display face, named `family`, in a temporary folder that is removed
    when the run ends."""
    global _FONT_DIR
    from fontTools.ttLib import TTFont
    from fontTools.varLib.instancer import instantiateVariableFont
    if _FONT_DIR is None:
        _FONT_DIR = Path(tempfile.mkdtemp(prefix='site-fonts-'))
        atexit.register(shutil.rmtree, _FONT_DIR, True)
    out = _FONT_DIR / f'{family.replace(" ", "-")}-{weight}.ttf'
    if not out.exists():
        font = TTFont(FONT_FILE)
        font.flavor = None
        for tag in ('GPOS', 'GDEF'):   # matplotlib reads no OpenType layout; dropping it avoids an old instancer bug
            if tag in font:
                del font[tag]
        font = instantiateVariableFont(font, {'opsz': 14, 'wght': weight})
        for rec in font['name'].names:
            if rec.nameID in (1, 4, 16):
                rec.string = family
            elif rec.nameID == 2:
                rec.string = 'Regular'
            elif rec.nameID == 6:
                rec.string = family.replace(' ', '')
            elif rec.nameID == 17:
                rec.string = 'Regular'
        font['OS/2'].usWeightClass = 400
        font.save(out)
    return out


def setup():
    """Register the two faces with matplotlib; DejaVu Sans covers any glyph the site's subset lacks."""
    for weight, family in ((400, TEXT), (650, LABEL)):
        font_manager.fontManager.addfont(str(_instance(weight, family)))
    plt.rcParams.update({
        'font.family': [TEXT, 'DejaVu Sans'],
        'mathtext.fontset': 'custom', 'mathtext.rm': TEXT, 'mathtext.it': TEXT, 'mathtext.bf': LABEL,
        'svg.fonttype': 'path', 'svg.hashsalt': 'site', 'axes.unicode_minus': True,
        'figure.facecolor': 'none', 'axes.facecolor': 'none', 'savefig.facecolor': 'none',
        'savefig.transparent': True, 'font.size': 10.5,
    })


def style_axes(ax, t, grid='y'):
    """No box: a hairline grid, light axis lines on the left and bottom, and ink-2 tick labels."""
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(t['rule2'])
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=t['ink2'], labelcolor=t['ink2'], labelsize=9.5, width=0.8, length=3.5)
    ax.xaxis.label.set_color(t['ink'])
    ax.yaxis.label.set_color(t['ink'])
    ax.xaxis.label.set_size(10.5)
    ax.yaxis.label.set_size(10.5)
    if grid:
        ax.grid(axis=grid, color=t['rule'], linewidth=0.7)
    ax.set_axisbelow(True)


def legend(ax, t, **kw):
    lg = ax.legend(frameon=False, fontsize=9.5, labelcolor=t['ink2'], **kw)
    return lg


def save(fig, path, kind='svg'):
    """Write the figure: SVG with text as outlines and no date, or lossless WebP at 2x (200 dpi). Returns the size in
    bytes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == 'svg':
        fig.savefig(path, format='svg', metadata={'Date': None, 'Creator': None}, transparent=True)
    else:
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=200, transparent=True)
        Image.open(buf).save(path, format='WEBP', lossless=True, method=6)
    return path.stat().st_size


# ---- image grids -----------------------------------------------------------------------------------------------

def _webp_bytes(img, quality=None):
    buf = io.BytesIO()
    if quality is None:
        img.save(buf, format='WEBP', lossless=True, method=6)
    else:
        img.save(buf, format='WEBP', quality=quality, method=6)
    return buf.getvalue()


def save_webp(img, path, quality=None):
    """Write a PIL image as lossless WebP, or as lossy WebP at `quality`. Returns the size in bytes."""
    data = _webp_bytes(img, quality)
    Path(path).write_bytes(data)
    return len(data)


def webp_matches(img, path, quality=None):
    """True if the file is exactly the WebP encoding of `img` at these settings (same bytes)."""
    return Path(path).read_bytes() == _webp_bytes(img, quality)


def check_tiles(img, tiles, boxes, expected):
    """Compare every tile of a composed grid with its source, pixel for pixel, and check the count.

    `img` is the composed image (a PIL image, or a lossless file read back), `tiles` the source arrays (H x W x 3 or
    x 4), `boxes` their (x, y) top-left corners, and `expected` the number of tiles the original grid has. Fully
    opaque source pixels must match exactly, and the tile's area must be opaque."""
    a = np.asarray(img.convert('RGBA'))
    if not (len(tiles) == len(boxes) == expected):
        return {'tiles': len(tiles), 'boxes': len(boxes), 'expected': expected, 'match': False}
    bad = []
    for i, (t, (x, y)) in enumerate(zip(tiles, boxes)):
        t = np.asarray(t)
        h, w = t.shape[:2]
        region = a[y:y + h, x:x + w]
        if region.shape[:2] != (h, w) or not np.array_equal(region[..., :3], t[..., :3]) \
                or not (region[..., 3] == 255).all():
            bad.append(i)
    return {'tiles': len(tiles), 'expected': expected, 'match': not bad, 'mismatched': bad[:5]}


# ---- charts: what a figure draws -------------------------------------------------------------------------------

def _arr(a):
    a = np.ma.filled(np.ma.asarray(a, dtype=float), np.nan)
    return np.round(a, 10)


def _shown(artist):
    return artist.get_visible() and (artist.get_alpha() is None or artist.get_alpha() > 0)


def _color(c):
    try:
        return to_hex(to_rgba(c), keep_alpha=True)
    except (ValueError, TypeError):
        return str(c)


def _colors(cs):
    cs = np.atleast_2d(cs) if len(cs) else []
    return tuple(sorted({_color(c) for c in cs}))


def _style(a):
    """How an artist marks its data, as (color, line style, marker, marker face): what the reader tells series by."""
    if isinstance(a, (tuple, list)):
        return tuple(_style(x) for x in a)
    if isinstance(a, Line2D):
        ls = a.get_linestyle()
        ls = None if ls in ('None', '', ' ', 'none') else ls
        mk = a.get_marker()
        mk = None if mk in ('None', None, '', ' ', 'none') else str(mk)
        return (_color(a.get_color()) if ls or mk else None, ls, mk,
                _color(a.get_markerfacecolor()) if mk else None)
    if isinstance(a, (QuadMesh, AxesImage)):
        return ('mapped', a.get_cmap().name if a.get_cmap() is not None else None, None, None)
    if isinstance(a, Collection):
        if a.get_array() is not None and len(a.get_array()):
            return ('mapped', a.get_cmap().name if a.get_cmap() is not None else None, None, None)
        fc = _colors(a.get_facecolor())
        ec = _colors(a.get_edgecolor()) if isinstance(a, LineCollection) or not fc else ()
        return (fc or ec, None, None, None)
    if isinstance(a, Patch):
        return (_color(a.get_facecolor()), None, None, None)
    return (type(a).__name__, None, None, None)


def _form(style):
    """'line' for a style with a line or marker, 'fill' for a filled area, 'group' for a combined handle."""
    if style and isinstance(style[0], tuple) and len(style) and all(isinstance(x, tuple) and len(x) == 4 for x in style):
        return 'group'
    return 'line' if (style[1] or style[2]) else 'fill'


def _mapping(a):
    """A color-mapped artist's colormap name, and its color limits (and extent, for an image) as an array."""
    cmap = a.get_cmap().name if a.get_cmap() is not None else None
    lim = list(a.get_clim())
    if isinstance(a, AxesImage):
        lim += list(a.get_extent())
    return cmap, _arr(lim)


def _items(fig):
    """Every shown data artist on the figure's data axes, as (axes index, kind, array, style)."""
    out = []
    axes = [ax for ax in fig.axes if ax.get_label() != '<colorbar>']
    for i, ax in enumerate(axes):
        for ln in ax.lines:
            if not _shown(ln):
                continue
            xy = np.column_stack([np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)])
            if len(xy):
                out.append((i, 'line', _arr(xy), _style(ln)))
        for c in ax.collections:
            if not _shown(c):
                continue
            if isinstance(c, QuadMesh):
                cmap, lim = _mapping(c)
                out.append((i, f'mesh ({cmap})', _arr(c.get_array()), _style(c)))
                out.append((i, 'mesh color limits', lim, _style(c)))
            elif isinstance(c, LineCollection):
                segs = c.get_segments()
                if len(segs):
                    out.append((i, 'segments', _arr(np.concatenate(segs)), _style(c)))
            elif isinstance(c, PolyCollection):
                verts = [p.vertices for p in c.get_paths()]
                if len(verts):
                    out.append((i, 'polygons', _arr(np.concatenate(verts)), _style(c)))
            elif isinstance(c, Collection):
                off = c.get_offsets()
                if len(off):
                    out.append((i, 'points', _arr(off), _style(c)))
                if c.get_array() is not None and len(c.get_array()):
                    cmap, lim = _mapping(c)
                    out.append((i, f'point values ({cmap})', _arr(c.get_array()), _style(c)))
                    out.append((i, 'point color limits', lim, _style(c)))
        for p in ax.patches:
            if not _shown(p):
                continue
            if isinstance(p, Rectangle):
                out.append((i, 'rectangle', _arr([p.get_x(), p.get_y(), p.get_width(), p.get_height()]), _style(p)))
            elif isinstance(p, Patch):
                out.append((i, 'patch', _arr(p.get_path().transformed(p.get_patch_transform()).vertices), _style(p)))
        for im in ax.images:
            if isinstance(im, AxesImage) and _shown(im):
                cmap, lim = _mapping(im)
                out.append((i, f'image ({cmap})', _arr(im.get_array()), _style(im)))
                out.append((i, 'image color limits and extent', lim, _style(im)))
    return out


def plotted_arrays(fig):
    """Every data series the figure's axes draw, as (axes index, kind, array), in a stable order. Hidden artists and
    empty lines (legend proxies) are left out."""
    return [x[:3] for x in _items(fig)]


def axes_frames(fig):
    """Each data axes' limits and scales, and its ticks where the code set them explicitly."""
    out = []
    for ax in fig.axes:
        if ax.get_label() == '<colorbar>':
            continue
        d = {'xlim': [round(v, 10) for v in ax.get_xlim()], 'ylim': [round(v, 10) for v in ax.get_ylim()],
             'xscale': ax.get_xscale(), 'yscale': ax.get_yscale()}
        for name, axis in (('xticks', ax.xaxis), ('yticks', ax.yaxis)):
            if isinstance(axis.get_major_locator(), FixedLocator):
                d[name] = [round(float(v), 10) for v in axis.get_ticklocs()]
        out.append(d)
    return out


def _words(fig):
    """Every word the figure shows: titles, axis labels, annotations, legend entries, and the labels of explicitly set
    ticks. Line breaks and spacing don't count; the minus sign is read as a hyphen."""
    fig.canvas.draw()
    texts = list(fig.texts)
    if getattr(fig, '_suptitle', None) is not None:
        texts.append(fig._suptitle)
    legends = list(fig.legends)
    for ax in fig.axes:
        texts += [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label] + list(ax.texts)
        if ax.get_legend() is not None:
            legends.append(ax.get_legend())
        for axis in (ax.xaxis, ax.yaxis):
            if isinstance(axis.get_major_locator(), FixedLocator):
                texts += [t for t in axis.get_ticklabels() if t.get_visible()]
    for lg in legends:
        texts += list(lg.get_texts())
        if lg.get_title() is not None:
            texts.append(lg.get_title())
    words, seen = Counter(), set()
    for t in texts:
        if t is None or id(t) in seen:   # a suptitle is also in fig.texts; count each text once
            continue
        seen.add(id(t))
        if t.get_visible():
            words.update(t.get_text().replace('−', '-').split())
    return words


def _legend_styles(fig):
    """Each legend entry's label and the style of its handle."""
    out = {}
    legends = list(fig.legends) + [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]
    for lg in legends:
        for h, t in zip(lg.legend_handles, lg.get_texts()):
            try:
                out[' '.join(t.get_text().split())] = _style(h)
            except Exception:  # an unusual handle: the entry is left out of the mapping
                continue
    return out


def _key(item):
    i, kind, a = item[:3]
    return (i, kind, a.shape, hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest())


def digest(items):
    """One SHA-256 over every series, in a stable order."""
    h = hashlib.sha256()
    for k in sorted(_key(x) for x in items):
        h.update(repr(k).encode())
    return h.hexdigest()


def compare(original_fig, site_fig):
    """Check a site chart against the figure the study's own code draws.

    - Data: the same shown series (in any order) on axes with the same limits and scales, and the same ticks where
      the original sets them explicitly; for a color-mapped panel, the same colormap, color limits, and extent.
    - Encoding: each original style (color, line style, marker, marker face) maps to exactly one site style and back,
      and a series whose legend entry names it keeps that entry's style, so two series can't trade looks.
    - Words: every word the original shows appears in the site version as often.
    """
    a, b = _items(original_fig), _items(site_fig)
    ka, kb = Counter(_key(x) for x in a), Counter(_key(x) for x in b)
    fa, fb = axes_frames(original_fig), axes_frames(site_fig)

    by_a, by_b = {}, {}
    for x in a:
        by_a.setdefault(_key(x), []).append(x[3])
    for x in b:
        by_b.setdefault(_key(x), []).append(x[3])
    pairs = [(by_a[k][0], by_b[k][0]) for k in by_a if k in by_b and len(by_a[k]) == 1 and len(by_b[k]) == 1]
    fwd, back = {}, {}
    for so, ss in pairs:
        fwd.setdefault(so, set()).add(ss)
        back.setdefault(ss, set()).add(so)
    one_to_one = all(len(v) == 1 for v in fwd.values()) and all(len(v) == 1 for v in back.values())
    la, lb = _legend_styles(original_fig), _legend_styles(site_fig)
    # An entry's handle can be drawn differently (a band and line as a pair, say); map only like with like.
    legend_map = {la[k]: lb[k] for k in la if k in lb and _form(la[k]) == _form(lb[k])}
    legend_ok = all(ss == legend_map[so] for so, ss in pairs if so in legend_map)

    wa, wb = _words(original_fig), _words(site_fig)
    missing_words = sorted((wa - wb).elements())
    result = {
        'series': len(a),
        'points': int(sum(x[2].size for x in a)),
        'same_series': ka == kb,
        'same_axes': fa == fb,
        'same_encoding': one_to_one and legend_ok,
        'same_words': not missing_words,
        'sha256': digest(b),
    }
    result['match'] = all(result[k] for k in ('same_series', 'same_axes', 'same_encoding', 'same_words'))
    if not result['match']:
        result['only_in_original'] = [k[:3] for k in (ka - kb)][:5]
        result['only_in_site'] = [k[:3] for k in (kb - ka)][:5]
        result['missing_words'] = missing_words[:20]
        result['styles_not_one_to_one'] = [[repr(k), sorted(map(repr, v))] for k, v in
                                           list(fwd.items()) + list(back.items()) if len(v) > 1][:5]
        result['legend_mismatch'] = [[repr(so), repr(ss)] for so, ss in pairs
                                     if so in legend_map and ss != legend_map[so]][:5]
        if fa != fb:
            result['axes_original'], result['axes_site'] = fa, fb
    return result


def capture(fn, *args, **kwargs):
    """Run a plotting function from the study's own code without writing its file; return the figures it saved."""
    from matplotlib.figure import Figure
    figs, original = [], Figure.savefig
    Figure.savefig = lambda self, *a, **k: figs.append(self)
    try:
        fn(*args, **kwargs)
    finally:
        Figure.savefig = original
    return figs


def write_manifest(path, manifest):
    Path(path).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
