"""The Generative AI course book's style for a study's chart figures, in light and dark.

A study's renderer runs the study's own plotting code unchanged and catches each figure at
`savefig`. This module then:

- records every plotted array (lines, points, bars, bands, error bars, images, and text placed in
  data coordinates), with the axis limits and scales;
- recolors the figure by role: each color the plotting code used maps to a role (the chapter's
  ink, the book's ink, or a step of its gray ramp), and the axes, ticks, and grid take the book's
  hairline colors on a transparent background;
- fails if any color is left that the theme doesn't define, and if the recolored figure's arrays
  differ from the recorded ones;
- writes the figure as SVG (text as outlines, so no font is needed to view it) when it stays under
  300 KiB, and as lossless WebP at twice the figure's size otherwise.

Pictures (photos, generated images, and figures with no saved data) keep their pixels and are set
on a mat in each theme. The fonts are the book's own, read from `docs/assets/themes/specimen/fonts/`
and instanced at the size the book uses for labels and tables (Bricolage Grotesque, optical size 14).
"""
import hashlib
import io
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

# The book's neutral ramp, from stock (n0) to ink (n10), and each chapter's spot ink (day, night).
RAMP = {"n0": "#fcfcfa", "n1": "#f6f6f2", "n2": "#ecece7", "n3": "#dcdcd6", "n4": "#bdbdb6",
        "n5": "#96968f", "n6": "#66665f", "n7": "#50504b", "n8": "#363632", "n9": "#20201e",
        "n10": "#121211"}
INKS = {"I": ("#285cc2", "#9bbeff"), "II": ("#006c93", "#60cbff"), "III": ("#06717a", "#2ad5e5"),
        "IV": ("#007463", "#43d9be"), "V": ("#02782e", "#80d58d"), "VI": ("#5e6b01", "#b6c963"),
        "VII": ("#7e5e01", "#e4b750"), "VIII": ("#944f04", "#fca864"), "IX": ("#af2d18", "#fea28f"),
        "X": ("#ad2751", "#ff9daf"), "XI": ("#9e3081", "#f59cd8"), "XII": ("#7a41af", "#d1a9ff")}

SVG_LIMIT = 300 * 1024   # bytes (300 KiB)


def _savefig(fig, *args, **kwargs):
    """matplotlib's own Figure.savefig, even while Catch has replaced it."""
    from matplotlib.figure import Figure
    return getattr(Figure, "_site_original_savefig", Figure.savefig)(fig, *args, **kwargs)


def theme(mode, chapter):
    """Role colors for one mode. The series roles run accent, ink, gray, then a second gray."""
    day, night = INKS[chapter]
    r = RAMP
    if mode == "light":
        return {"mode": mode, "chapter": chapter, "paper": r["n0"], "ink": r["n10"], "ink2": r["n7"],
                "ink3": r["n6"], "axis": r["n5"], "grid": r["n3"], "accent": day, "s1": r["n10"],
                "s2": r["n5"], "s3": r["n7"], "s4": r["n4"], "mat": r["n0"], "mat_line": r["n3"]}
    return {"mode": mode, "chapter": chapter, "paper": r["n10"], "ink": r["n1"], "ink2": r["n4"],
            "ink3": r["n5"], "axis": r["n6"], "grid": r["n8"], "accent": night, "s1": r["n1"],
            "s2": r["n5"], "s3": r["n3"], "s4": r["n7"], "mat": r["n9"], "mat_line": r["n8"]}


ROLES = ("paper", "ink", "ink2", "ink3", "axis", "grid", "accent", "s1", "s2", "s3", "s4")


# ── Fonts ───────────────────────────────────────────────────────────────

def setup_fonts(repo, cache=None):
    """Instance the book's display face at optical size 14 (weights 400 and 600) and register it
    with matplotlib as "Specimen Chart". Returns {font file: sha256} for the manifest and the
    rcParams that select it (applied only to the styled runs)."""
    from fontTools.ttLib import TTFont
    from fontTools.varLib import instancer
    from matplotlib import font_manager

    src = Path(repo) / "docs/assets/themes/specimen/fonts/bricolage-grotesque.woff2"
    # one cache per font file, reused by every run
    cache = Path(cache or Path(tempfile.gettempdir()) / f"site-fonts-{sha256_file(src)[:12]}")
    cache.mkdir(parents=True, exist_ok=True)
    for wght, style in ((400, "Regular"), (600, "SemiBold")):
        out = cache / f"specimen-chart-{wght}.ttf"
        if not out.exists():
            f = TTFont(str(src))
            f.flavor = None
            # matplotlib kerns only from a legacy 'kern' table, so the OpenType positioning table is
            # dropped before instancing (older fontTools releases can't instance this one)
            if "GPOS" in f:
                del f["GPOS"]
            f = instancer.instantiateVariableFont(f, {"opsz": 14, "wght": wght})
            name = f["name"]
            for rec in list(name.names):
                if rec.nameID in (1, 2, 3, 4, 6, 16, 17):
                    name.removeNames(nameID=rec.nameID)
            full = f"Specimen Chart {style}"
            for nid, val in ((1, "Specimen Chart"), (2, style if style == "Regular" else "Regular"),
                             (4, full), (6, full.replace(" ", "")), (16, "Specimen Chart"), (17, style),
                             (3, full)):
                name.setName(val, nid, 3, 1, 0x409)
            f["OS/2"].usWeightClass = wght
            f.save(str(out))
        font_manager.fontManager.addfont(str(out))
    return {src.relative_to(repo).as_posix(): sha256_file(src)}, {
        "font.family": ["Specimen Chart", "DejaVu Sans"],
        "mathtext.fontset": "custom", "mathtext.rm": "Specimen Chart",
        "mathtext.it": "Specimen Chart", "mathtext.bf": "Specimen Chart:semibold",
        "mathtext.fallback": "stixsans",
        "axes.titleweight": "semibold", "svg.fonttype": "path", "svg.hashsalt": "site-figures",
    }


# ── Hashes ──────────────────────────────────────────────────────────────

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_path(path):
    """A file's sha256, or for a folder the sha256 of its files' relative paths and hashes."""
    path = Path(path)
    if path.is_file():
        return sha256_file(path)
    h = hashlib.sha256()
    for f in sorted(q for q in path.rglob("*") if q.is_file()):
        h.update(f.relative_to(path).as_posix().encode() + b"\0" + sha256_file(f).encode() + b"\n")
    return h.hexdigest()


def _arr(a):
    a = np.ma.asarray(a)
    return np.ascontiguousarray(np.ma.getdata(a)), np.ma.getmaskarray(a)


def _h(a):
    """Full sha256 of an array's dtype, shape, values, and mask."""
    data, mask = _arr(a)
    if data.dtype == object:
        data = np.array([repr(x) for x in data.ravel()]).reshape(data.shape)
    h = hashlib.sha256(f"{data.dtype.str}{data.shape}".encode())
    h.update(data.tobytes())
    if mask.any():
        h.update(b"mask" + np.packbits(mask).tobytes())
    return h.hexdigest()


def _axes_tree(fig):
    """The figure's axes and every child axes (secondary axes, insets), in a fixed order."""
    out, stack = [], list(fig.axes)
    while stack:
        a = stack.pop(0)
        if a in out:
            continue
        out.append(a)
        stack[0:0] = list(getattr(a, "child_axes", []))
    return out


def _main_color(art):
    """The color that identifies a legend entry's artist, as hex, or None."""
    from matplotlib.colors import to_rgba
    from matplotlib.collections import Collection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    try:
        if isinstance(art, Line2D):
            c = art.get_color() if str(art.get_linestyle()).lower() not in ("none", "", " ") else art.get_markeredgecolor()
            if isinstance(c, str) and c.lower() == "none":
                c = art.get_markerfacecolor()
            return _hex(to_rgba(c))
        if isinstance(art, Collection):
            fc = art.get_facecolor()
            c = fc[0] if len(fc) and fc[0][3] > 0 else (art.get_edgecolor()[0] if len(art.get_edgecolor()) else None)
            return _hex(c) if c is not None else None
        if isinstance(art, Patch):
            return _hex(art.get_facecolor()) if art.get_facecolor()[3] > 0 else _hex(art.get_edgecolor())
    except Exception:
        return None
    return None


def legend_check(fig):
    """Each legend entry against the plotted artist with the same label: [(label, handle color, artist color)]
    for every entry whose colors differ. A swapped handle shows here."""
    from matplotlib.container import BarContainer, ErrorbarContainer
    rows = []
    legends = [(ax, ax.get_legend()) for ax in _axes_tree(fig) if ax.get_legend() is not None]
    legends += [(None, lg) for lg in fig.legends]
    for ax, leg in legends:
        axes = [ax] if ax is not None else _axes_tree(fig)
        by_label = {}
        for a in axes:
            for art in list(a.lines) + list(a.collections) + list(a.patches):
                by_label.setdefault(str(art.get_label()), art)
            for ct in a.containers:
                if isinstance(ct, ErrorbarContainer) and ct.lines[0] is not None:
                    by_label.setdefault(str(ct.get_label()), ct.lines[0])
                elif isinstance(ct, BarContainer) and len(ct.patches):
                    by_label.setdefault(str(ct.get_label()), ct.patches[0])
        handles = getattr(leg, "legend_handles", None) or getattr(leg, "legendHandles", [])
        for hd, tx in zip(handles, leg.get_texts()):
            art = by_label.get(tx.get_text())
            if art is None or hd is None:
                continue
            a, b = _main_color(hd), _main_color(art)
            if a != b:
                rows.append([tx.get_text(), a, b])
    return rows


KNOWN_CHILDREN = ("Line2D", "Text", "Annotation", "Spine", "XAxis", "YAxis", "Legend", "Rectangle", "AxesImage",
                  "PathCollection", "LineCollection", "PolyCollection", "FillBetweenPolyCollection", "QuadMesh",
                  "Polygon", "Wedge", "Circle", "Ellipse", "FancyBboxPatch", "FancyArrowPatch", "SecondaryAxis",
                  "Axes", "EventCollection", "PatchCollection", "BarContainer")


def capture(fig):
    """Every plotted array in the figure, axes by axes (child axes included).

    Records data, not style: vertices, offsets, sizes, values, image arrays with their extent, origin,
    colormap, and normalization, limits, scales, tick values and labels, legend entries, text with its
    anchor and coordinate system, and the type of any child artist this module doesn't know."""
    from matplotlib.collections import Collection
    from matplotlib.image import AxesImage
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.text import Annotation

    out = []
    for ai, ax in enumerate(_axes_tree(fig)):
        rec = {"axes": ai, "type": type(ax).__name__,
               "xlim": [float(v) for v in ax.get_xlim()], "ylim": [float(v) for v in ax.get_ylim()],
               "xscale": ax.get_xscale(), "yscale": ax.get_yscale(),
               "xticks": [float(v) for v in ax.get_xticks()], "yticks": [float(v) for v in ax.get_yticks()],
               "xticklabels": [t.get_text() for t in ax.get_xticklabels()],
               "yticklabels": [t.get_text() for t in ax.get_yticklabels()],
               "title": _get(ax, "get_title"), "xlabel": ax.xaxis.get_label().get_text(),
               "ylabel": ax.yaxis.get_label().get_text(), "visible": ax.get_visible(), "series": []}
        for ln in ax.lines:
            if isinstance(ln, Line2D):
                rec["series"].append({"kind": "line", "label": str(ln.get_label()), "marker": str(ln.get_marker()),
                                      "linestyle": str(ln.get_linestyle()), "drawstyle": ln.get_drawstyle(),
                                      "visible": ln.get_visible(), "n": int(len(ln.get_xydata())),
                                      "hash": _h(ln.get_xydata())})
        for c in ax.collections:
            if isinstance(c, Collection):
                paths = c.get_paths()
                verts = [p.vertices for p in paths]
                codes = [p.codes if p.codes is not None else np.zeros(0, np.uint8) for p in paths]
                norm = getattr(c, "norm", None)
                rec["series"].append({
                    "kind": type(c).__name__, "label": str(c.get_label()), "visible": c.get_visible(),
                    "offsets": _h(c.get_offsets()), "n_offsets": int(len(c.get_offsets())),
                    "offset_transform": "data" if c.get_offset_transform() == ax.transData else
                                        type(c.get_offset_transform()).__name__,
                    "paths": _h(np.concatenate(verts)) if verts else None, "n_paths": len(paths),
                    "path_lengths": [int(len(v)) for v in verts][:2000],
                    "codes": _h(np.concatenate(codes)) if codes else None,
                    "sizes": _h(c.get_sizes()) if hasattr(c, "get_sizes") and len(c.get_sizes()) else None,
                    "values": _h(c.get_array()) if c.get_array() is not None else None,
                    "cmap": c.get_cmap().name if c.get_array() is not None else None,
                    "norm": [type(norm).__name__, float(norm.vmin), float(norm.vmax)]
                            if c.get_array() is not None and norm is not None and norm.vmin is not None else None})
        for p in ax.patches:
            if isinstance(p, Patch):
                v = p.get_patch_transform().transform(p.get_path().vertices)
                rec["series"].append({"kind": type(p).__name__, "label": str(p.get_label()),
                                      "visible": p.get_visible(), "hash": _h(v)})
        for im in ax.images:
            if isinstance(im, AxesImage):
                two_d = np.ndim(im.get_array()) == 2
                rec["series"].append({"kind": "image", "shape": list(np.shape(im.get_array())),
                                      "hash": _h(im.get_array()), "extent": [float(v) for v in im.get_extent()],
                                      "origin": im.origin, "interpolation": im.get_interpolation(),
                                      "visible": im.get_visible(),
                                      "cmap": im.get_cmap().name if two_d else None,
                                      "norm": type(im.norm).__name__ if two_d else None,
                                      "clim": [float(v) for v in im.get_clim()] if two_d else None})
        for t in ax.texts:
            item = {"kind": type(t).__name__, "text": t.get_text(), "visible": t.get_visible(),
                    "position": [float(v) for v in np.ravel(t.get_position())]}
            if isinstance(t, Annotation):
                item["xy"] = [float(v) for v in np.ravel(t.xy)]
                item["xycoords"] = str(t.xycoords)
            rec["series"].append(item)
        others = sorted({type(ch).__name__ for ch in ax.get_children()} - set(KNOWN_CHILDREN))
        if others:
            rec["other_artists"] = others
        leg = ax.get_legend()
        if leg is not None:
            rec["legend"] = [t.get_text() for t in leg.get_texts()]
        out.append(rec)
    if fig.legends:
        out.append({"figure_legends": [[t.get_text() for t in lg.get_texts()] for lg in fig.legends]})
    out.append({"suptitle": fig._suptitle.get_text() if fig._suptitle else None,
                "figure_texts": [t.get_text() for t in fig.texts]})
    return out


def _get(obj, name):
    f = getattr(obj, name, None)
    return f() if callable(f) else None


def series_hashes(cap):
    """One short hash per recorded series, in order, so a replay can find which one differs."""
    return [hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest()[:16]
            for a in cap for s in a.get("series", [])]


def digest(cap):
    return hashlib.sha256(json.dumps(cap, sort_keys=True).encode()).hexdigest()


def count_series(cap):
    return sum(len(a.get("series", [])) for a in cap)


def compare(a, b):
    """'same' or the first difference between two captures."""
    if digest(a) == digest(b):
        return "same"
    ja, jb = json.dumps(a, sort_keys=True, indent=0).splitlines(), json.dumps(b, sort_keys=True, indent=0).splitlines()
    for i, (x, y) in enumerate(zip(ja, jb)):
        if x != y:
            return f"differs at line {i}: {x[:120]} != {y[:120]}"
    return f"differs in length: {len(ja)} != {len(jb)}"


# ── Recolor ─────────────────────────────────────────────────────────────

def _hex(rgba):
    from matplotlib.colors import to_hex
    return to_hex(rgba, keep_alpha=False).lower()


# Colors every figure may use without a mapping: black and the matplotlib defaults map to the book's
# ink and hairlines, and white (hollow markers, gaps between bars) to the paper.
BASE_MAP = {"#000000": "ink", "#ffffff": "paper", "#b0b0b0": "grid"}


class Recolor:
    """Map every color in a figure to a theme role. `cmap` is {original hex: role}."""

    def __init__(self, th, cmap):
        self.th = th
        self.cmap = {k.lower(): v for k, v in {**BASE_MAP, **cmap}.items()}
        self.missing = set()
        from matplotlib.colors import to_rgba
        self.theme_colors = {_hex(to_rgba(th[k])) for k in ROLES}

    def __call__(self, c):
        from matplotlib.colors import to_rgba
        if c is None or (isinstance(c, str) and c.lower() == "none"):
            return c
        rgba = to_rgba(c)
        if rgba[3] == 0:
            # stays invisible: an RGBA tuple here would take the artist's own alpha (a legend frame's 0.8)
            return "none"
        key = _hex(rgba)
        if key in self.theme_colors:
            return rgba
        role = self.cmap.get(key)
        if role is None:
            self.missing.add(key)
            return rgba
        new = to_rgba(self.th[role] if role in self.th else role)
        return (new[0], new[1], new[2], rgba[3])

    def many(self, arr):
        arr = np.asarray(arr)
        if arr.size == 0 or (arr[:, 3] == 0).all():
            return "none" if arr.size else arr
        from matplotlib.colors import to_rgba
        return np.array([to_rgba(self(tuple(x))) for x in arr])


TEXT_FLOOR = 8.0   # points: no text in a site figure is set smaller


def restyle(fig, th, cmap, hide_box=True, text_floor=TEXT_FLOOR):
    """Recolor a caught figure in place for theme `th`, and raise any text under `text_floor` points
    to it. Returns the set of unmapped colors."""
    from matplotlib.collections import Collection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.text import Text
    from matplotlib.spines import Spine

    rc = Recolor(th, cmap)
    secondary = set()
    every_axes = []
    stack = list(fig.axes)
    while stack:
        a = stack.pop(0)
        if a in every_axes:
            continue
        every_axes.append(a)
        for ch in getattr(a, "child_axes", []):
            secondary.add(ch)
            stack.append(ch)
    fig.patch.set_facecolor("none")
    fig.patch.set_edgecolor("none")
    frame = set()
    tick_labels = set()
    grid_lines = set()
    tick_lines = set()
    for ax in every_axes:
        frame.add(ax.patch)
        has_image = bool(ax.images)
        if ax.patch.get_facecolor()[3] > 0 and _hex(ax.patch.get_facecolor()) in ("#ffffff",):
            ax.patch.set_facecolor("none")
        else:
            ax.patch.set_facecolor(rc(ax.patch.get_facecolor()))
        for side, sp in ax.spines.items():
            frame.add(sp)
            if hide_box and not has_image and side in ("top", "right") and sp.get_visible():
                # a secondary axis keeps its own spine
                if ax not in secondary:
                    sp.set_visible(False)
            sp.set_edgecolor(th["axis"])
            sp.set_linewidth(min(sp.get_linewidth(), 0.8))
        for axis in (ax.xaxis, ax.yaxis):
            for t in axis.get_ticklabels(minor=False) + axis.get_ticklabels(minor=True):
                tick_labels.add(t)
            for g in axis.get_gridlines():
                grid_lines.add(g)
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                tick_lines.update([tk.tick1line, tk.tick2line])
                grid_lines.add(tk.gridline)
                tick_labels.update([tk.label1, tk.label2])
            axis.label.set_color(rc(axis.label.get_color()))
        ax.tick_params(which="both", colors=th["axis"], labelcolor=th["ink2"])
        leg = ax.get_legend()
        if leg is not None:
            _legend(leg, th, rc)
    for lg in fig.legends:
        _legend(lg, th, rc)
    for art in fig.findobj():
        if art in frame or art is fig.patch:
            continue
        if isinstance(art, Text):
            if text_floor and art.get_fontsize() < text_floor:
                art.set_fontsize(text_floor)
            if art in tick_labels:
                art.set_color(th["ink2"])
            else:
                art.set_color(rc(art.get_color()))
            bb = art.get_bbox_patch()
            if bb is not None:
                bb.set_facecolor(rc(bb.get_facecolor()))
                bb.set_edgecolor(rc(bb.get_edgecolor()))
        elif isinstance(art, Line2D):
            if art in grid_lines:
                art.set_color(th["grid"])
            elif art in tick_lines:
                art.set_color(th["axis"])
                art.set_markeredgecolor(th["axis"])
            else:
                if str(art.get_linestyle()).lower() in ("none", "", " ") and _hex(art.get_color()) not in rc.cmap:
                    # a markers-only line whose markers carry their own colors: its line color is never drawn
                    pass
                else:
                    art.set_color(rc(art.get_color()))
                art.set_markerfacecolor(rc(art.get_markerfacecolor()))
                art.set_markeredgecolor(rc(art.get_markeredgecolor()))
                if art.get_markerfacecoloralt() not in (None, "none"):
                    art.set_markerfacecoloralt(rc(art.get_markerfacecoloralt()))
        elif isinstance(art, Collection):
            if not _is_mapped_image(art):
                art.set_facecolor(rc.many(art.get_facecolor()))
                art.set_edgecolor(rc.many(art.get_edgecolor()))
        elif isinstance(art, Patch) and not isinstance(art, Spine):
            if art.axes is not None and art is art.axes.patch:
                continue
            art.set_facecolor(rc(art.get_facecolor()))
            art.set_edgecolor(rc(art.get_edgecolor()))
    return rc.missing


def _is_mapped_image(c):
    # a collection drawn through a colormap (pcolormesh, a scatter colored by value) keeps its colormap
    return c.get_array() is not None


def _legend(leg, th, rc):
    leg.get_frame().set_facecolor("none")
    leg.get_frame().set_edgecolor("none")
    if leg.get_title() is not None:
        leg.get_title().set_color(th["ink2"])


def leftovers(fig, th):
    """Colors still in the figure that the theme doesn't define (images and colormapped
    collections excepted)."""
    from matplotlib.collections import Collection
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.text import Text

    allowed = {_hex(to_rgba(th[k])) for k in ROLES}
    found = set()
    current = [None]

    def chk(c):
        if c is None or (isinstance(c, str) and c.lower() == "none"):
            return
        rgba = to_rgba(c)
        if rgba[3] > 0 and _hex(rgba) not in allowed:
            found.add(f"{_hex(rgba)} ({type(current[0]).__name__} {_label(current[0])})")

    for art in fig.findobj():
        if not art.get_visible():
            continue
        current[0] = art
        if isinstance(art, Text):
            if art.get_text():
                chk(art.get_color())
        elif isinstance(art, Line2D):
            if len(art.get_xydata()) or art.get_marker() not in (None, "None", "", " "):
                if str(art.get_linestyle()).lower() not in ("none", "", " "):
                    chk(art.get_color())
                if art.get_marker() not in (None, "None", "", " "):
                    chk(art.get_markerfacecolor())
                    chk(art.get_markeredgecolor())
        elif isinstance(art, Collection) and not _is_mapped_image(art):
            for c in list(art.get_facecolor()) + list(art.get_edgecolor()):
                chk(tuple(c))
        elif isinstance(art, Patch):
            if art is fig.patch or (art.axes is not None and art is art.axes.patch):
                continue
            chk(art.get_facecolor())
            chk(art.get_edgecolor())
    return found


def _label(a):
    try:
        s = a.get_text() if hasattr(a, "get_text") else a.get_label()
    except Exception:
        s = ""
    return repr(str(s)[:30])


# ── Writing ─────────────────────────────────────────────────────────────

def stable_ids(svg):
    """Rename matplotlib's hashed clip-path and marker ids ("p" or "m" and ten hex digits) by order of first
    appearance, so the same drawing gives the same bytes under another matplotlib version."""
    import re
    names = {}
    for m in re.finditer(r'id="([pm][0-9a-f]{10})"', svg):
        old = m.group(1)
        if old not in names:
            names[old] = f"{'clip' if old[0] == 'p' else 'mark'}{len(names)}"
    if not names:
        return svg
    pat = re.compile(r'(?<=[#"])(' + "|".join(map(re.escape, names)) + r')(?=[")])')
    return pat.sub(lambda m: names[m.group(1)], svg)


def save_variant(fig, out_dir, stem, mode, save_kwargs, preview_dir=None, th=None):
    """Write <stem>.<mode>.svg, or .webp when the SVG would pass 300 KiB (307,200 bytes). Returns the
    manifest entry."""
    import matplotlib
    from PIL import Image

    kw = {k: v for k, v in save_kwargs.items() if k in ("bbox_inches", "pad_inches", "bbox_extra_artists")}
    out_dir = Path(out_dir)
    buf = io.BytesIO()
    with matplotlib.rc_context({"svg.fonttype": "path", "svg.hashsalt": "site-figures"}):
        _savefig(fig, buf, format="svg", transparent=True, metadata={"Date": None}, **kw)
    data = stable_ids(buf.getvalue().decode("utf-8")).encode("utf-8")
    dpi_base = 96
    import re
    if len(data) <= SVG_LIMIT:
        path = out_dir / f"{stem}.{mode}.svg"
        path.write_bytes(data)
        fmt = "svg"
        head = data[:2000].decode("utf-8", "replace")
        w_pt, h_pt = (float(re.search(fr'{k}="([0-9.]+)pt"', head).group(1)) for k in ("width", "height"))
        css = [round(w_pt * 4 / 3), round(h_pt * 4 / 3)]
    else:
        pbuf = io.BytesIO()
        _savefig(fig, pbuf, format="png", dpi=2 * dpi_base, transparent=True, **kw)
        im = Image.open(io.BytesIO(pbuf.getvalue())).convert("RGBA")
        path = out_dir / f"{stem}.{mode}.webp"
        im.save(path, format="WEBP", lossless=True, method=6)
        fmt = "webp"
        css = [round(im.width / 2), round(im.height / 2)]
    if preview_dir is not None and th is not None:
        Path(preview_dir).mkdir(parents=True, exist_ok=True)
        _savefig(fig, Path(preview_dir) / f"{stem}.{mode}.png", format="png", dpi=110,
                    facecolor=th["paper"], **kw)
    return {"path": path.name, "format": fmt, "bytes": path.stat().st_size, "sha256": sha256_file(path),
            "css_px": css}


def mat_picture(src, out_dir, stem, chapter, preview_dir=None):
    """Set a picture on a mat in each theme, pixels unchanged. Returns {mode: entry} and a check."""
    from PIL import Image

    im = Image.open(src)
    im.load()
    rgb = im.convert("RGB") if im.mode not in ("RGB", "RGBA") else im
    w, h = rgb.size
    pad = max(8, round(0.025 * max(w, h)))
    entries = {}
    for mode in ("light", "dark"):
        th = theme(mode, chapter)
        canvas = Image.new("RGB", (w + 2 * pad, h + 2 * pad), th["mat"])
        # a one-pixel hairline just outside the picture
        line = Image.new("RGB", (w + 2, h + 2), th["mat_line"])
        canvas.paste(line, (pad - 1, pad - 1))
        canvas.paste(rgb.convert("RGB"), (pad, pad))
        path = Path(out_dir) / f"{stem}.{mode}.webp"
        canvas.save(path, format="WEBP", lossless=True, method=6)
        back = Image.open(path).convert("RGB").crop((pad, pad, pad + w, pad + h))
        same = np.array_equal(np.asarray(back), np.asarray(rgb.convert("RGB")))
        entries[mode] = {"path": path.name, "format": "webp", "bytes": path.stat().st_size,
                         "sha256": sha256_file(path), "px": [canvas.width, canvas.height],
                         "pixels_kept": bool(same)}
        if preview_dir is not None:
            Path(preview_dir).mkdir(parents=True, exist_ok=True)
            canvas.save(Path(preview_dir) / f"{stem}.{mode}.png")
    check = {"source_pixels_sha256": hashlib.sha256(np.asarray(rgb.convert("RGB")).tobytes()).hexdigest(),
             "mat_px": pad, "pixels_kept": all(e["pixels_kept"] for e in entries.values())}
    return entries, check


def pixel_compare(a, b):
    """How a plain rerun's PNG compares with the committed one, on decoded RGBA: whether every value is
    equal, the share of pixels that differ at all, and the share that differ by more than 8 levels in a
    channel."""
    from PIL import Image
    ia, ib = Image.open(a).convert("RGBA"), Image.open(b).convert("RGBA")
    if ia.size != ib.size:
        return {"same_size": False, "committed": list(ia.size), "rerun": list(ib.size)}
    x = np.asarray(ia, dtype=np.int16)
    y = np.asarray(ib, dtype=np.int16)
    d = np.abs(x - y).max(axis=2)
    return {"same_size": True, "identical": bool((d == 0).all()),
            "pixels_differing_pct": round(float((d > 0).mean() * 100), 3),
            "pixels_differing_over_8_levels_pct": round(float((d > 8).mean() * 100), 3)}


# ── Catching figures ────────────────────────────────────────────────────

class Catch:
    """Patch Figure.savefig while the study's code runs. Each save whose file name is in `targets`
    goes to `handler(name, fig, kwargs)`; every other save is skipped (nothing is written)."""

    def __init__(self, targets, handler):
        self.targets = set(targets)
        self.handler = handler
        self.seen = []
        self.skipped = []

    def __enter__(self):
        from matplotlib.figure import Figure
        self._orig = Figure.savefig
        Figure._site_original_savefig = self._orig
        catch = self

        def savefig(fig, fname, *args, **kwargs):
            name = os.path.basename(str(fname))
            if name in catch.targets:
                catch.seen.append(name)
                catch.handler(name, fig, kwargs, lambda path, **kw: catch._orig(fig, path, *args, **{**kwargs, **kw}))
            else:
                catch.skipped.append(name)

        Figure.savefig = savefig
        return self

    def __exit__(self, *exc):
        from matplotlib.figure import Figure
        Figure.savefig = self._orig
        del Figure._site_original_savefig
        return False


# ── One study's charts, end to end ──────────────────────────────────────

def render_charts(repo, project, chapter, figures, run, out_dir, preview_dir=None):
    """Run the study's plotting code three times (plain, light, dark), catching the figures named in
    `figures` ({file name the code saves: spec}). A spec gives "stem" (the site file name), "cmap"
    ({original hex: role}), "committed" (the figure in the repository, from the project folder),
    "source" (the code that draws it), and "data" (the files it reads, from the project folder).
    `run(tmp)` runs the study's code with every output going under `tmp`.

    Returns the manifest entries. Raises if a figure isn't caught, a color is left unmapped, or a
    theme's arrays differ from the plain run's."""
    import matplotlib
    matplotlib.use("Agg")

    repo, project = Path(repo), Path(project)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fonts, site_rc = setup_fonts(repo)
    plain_rc = {k: matplotlib.rcParamsDefault[k] for k in site_rc}
    check_preview(repo, preview_dir)
    caps = {"plain": {}, "light": {}, "dark": {}, "light_before": {}, "dark_before": {}}
    legends = {"plain": {}, "light": {}, "dark": {}}
    outputs = {name: {} for name in figures}
    pixel = {}
    tmp_root = Path(tempfile.mkdtemp(prefix="site-figures-"))

    try:
        _three_runs(figures, chapter, run, tmp_root, project, preview_dir, out_dir, plain_rc, site_rc,
                    caps, outputs, pixel, legends)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    entries = []
    for name, spec in figures.items():
        plain = caps["plain"][name]
        checks = {m: compare(plain, caps[m][name]) for m in ("light", "dark")}
        checks.update({f"{m}_before_restyle": compare(plain, caps[f"{m}_before"][name]) for m in ("light", "dark")})
        for m in ("light", "dark"):
            checks[f"{m}_legend_entries_match_series"] = (
                "same as plain" if legends[m][name] == legends["plain"][name] else
                f"differs: {legends[m][name]} against plain {legends['plain'][name]}")
        ok = all(v in ("same", "same as plain") for v in checks.values())
        entries.append({
            "name": spec["stem"], "shown_as": name, "kind": "chart",
            "source": spec["source"],
            "data": [{"path": d, "sha256": sha256_path(project / d)} for d in spec.get("data", [])],
            "committed": {"path": spec["committed"], "sha256": sha256_file(project / spec["committed"])},
            "outputs": outputs[name],
            "check": {"arrays_same_as_plain_run": ok, "series": count_series(plain),
                      "arrays_sha256": digest(plain), "series_sha256": series_hashes(plain),
                      "details": checks,
                      "plain_rerun_vs_committed": pixel.get(name)},
            "roles": spec.get("cmap", {}),
            "note": spec.get("note"),
        })
        if not ok:
            raise SystemExit(f"{name}: arrays differ: {checks}")
    return entries, fonts


def _three_runs(figures, chapter, run, tmp_root, project, preview_dir, out_dir, plain_rc, site_rc,
                caps, outputs, pixel, legends):
    import matplotlib
    import matplotlib.pyplot as plt
    for mode in ("plain", "light", "dark"):
        tmp = tmp_root / mode
        tmp.mkdir()

        def handler(name, fig, kwargs, save_orig, mode=mode):
            spec = figures[name]
            if mode == "plain":
                caps["plain"][name] = capture(fig)
                legends["plain"][name] = sorted(row[0] for row in legend_check(fig))
                rerun = tmp / name
                save_orig(rerun)
                committed = project / spec["committed"]
                pixel[name] = pixel_compare(committed, rerun) if committed.suffix == ".png" else None
                if preview_dir is not None:
                    Path(preview_dir).mkdir(parents=True, exist_ok=True)
                    shutil.copy(rerun, Path(preview_dir) / f"{spec['stem']}.rerun.png")
                return
            th = theme(mode, chapter)
            caps[f"{mode}_before"][name] = capture(fig)
            missing = restyle(fig, th, spec.get("cmap", {}), hide_box=spec.get("hide_box", True),
                              text_floor=spec.get("text_floor", TEXT_FLOOR))
            if spec.get("after"):
                spec["after"](fig, th)
            left = leftovers(fig, th)
            if missing or left:
                raise SystemExit(f"{name} ({mode}): unmapped colors {sorted(missing | left)}")
            caps[mode][name] = capture(fig)
            # recolored, each legend entry must still take its own series' color: the entries whose handle
            # differs from its series must be the same as in the plain run (normally none)
            legends[mode][name] = sorted(row[0] for row in legend_check(fig))
            outputs[name][mode] = save_variant(fig, out_dir, spec["stem"], mode, kwargs, preview_dir, th)

        rc = plain_rc if mode == "plain" else site_rc
        with matplotlib.rc_context(rc):
            with Catch(figures, handler) as c:
                run(tmp)
            plt.close("all")
        missing = set(figures) - set(c.seen)
        if missing:
            raise SystemExit(f"{mode}: figures not drawn: {sorted(missing)}")


def picture_entry(project, src_rel, stem, chapter, out_dir, why, preview_dir=None, shown_as=None):
    """A picture kept as it is, on a mat."""
    project = Path(project)
    check_preview(project.parent, preview_dir)
    entries, check = mat_picture(project / src_rel, out_dir, stem, chapter, preview_dir)
    return {"name": stem, "shown_as": shown_as or Path(src_rel).name, "kind": "picture",
            "source": src_rel, "committed": {"path": src_rel, "sha256": sha256_file(project / src_rel)},
            "outputs": entries, "check": check, "note": why}


def check_preview(repo, preview_dir):
    """Previews are working files: refuse a preview folder inside the repository."""
    if preview_dir is None:
        return
    r, d = Path(repo).resolve(), Path(preview_dir).expanduser().resolve()
    if d == r or r in d.parents:
        raise SystemExit(f"--preview must be outside the repository: {preview_dir}")


def versions():
    """The library versions the figures were made with."""
    import platform
    out = {"python": platform.python_version()}
    for mod in ("numpy", "matplotlib", "pandas", "scipy", "PIL", "fontTools", "librosa", "soundfile"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "?")
        except Exception:
            pass
    try:
        from PIL import features
        out["libwebp"] = features.version("webp")
    except Exception:
        pass
    return out


def write_manifest(out_dir, project_name, chapter, entries, fonts, renderer):
    th_l, th_d = theme("light", chapter), theme("dark", chapter)
    m = {
        "project": project_name, "chapter": chapter,
        "renderer": renderer, "style": "site_style.py",
        "style_sha256": sha256_file(Path(__file__)),
        "fonts": fonts,
        "versions": versions(),
        "background": {"light": th_l["paper"], "dark": th_d["paper"],
                       "note": "Charts have transparent backgrounds and are drawn for these papers; "
                               "pictures carry their own mat."},
        "themes": {"light": {k: th_l[k] for k in ROLES}, "dark": {k: th_d[k] for k in ROLES}},
        "figures": entries,
    }
    p = Path(out_dir) / "manifest.json"
    p.write_text(json.dumps(m, indent=2, ensure_ascii=False) + "\n")
    return p
