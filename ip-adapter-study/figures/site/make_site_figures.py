"""Draw the chapter page's figures in the course book's style, light and dark.

The page shows three of the paper's figures:

- Fig. 1 and Fig. 2 are generated images that the paper crops and arranges. They are pictures: each is
  set on a mat in each theme with its pixels unchanged.
- Fig. 4 is a chart the paper draws with pgfplots (paper/sections/bark.tex, figure fig:bark) from the
  coordinates in paper/plot_bark.tex. It is redrawn here with matplotlib, keeping the paper's axis
  ranges, ticks, marks, and legend, three times (as drawn, then in the book's light and dark styles).
  Every plotted array is checked against the coordinates parsed from the paper's source, and those
  coordinates are checked against hw13_experiments/measures/bark_clips.csv.

Writes <name>.light.<ext> and <name>.dark.<ext> beside this file, and manifest.json with each figure's
source, data, and checks. Nothing else in the repository is written.

Usage, from the repository root:
    python ip-adapter-study/figures/site/make_site_figures.py [--preview DIR]
"""
import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import csv  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
REPO = PROJECT.parent
sys.path.insert(0, str(HERE))
import site_style as S  # noqa: E402

CHAPTER = "X"
SHOWN = f"../docs/{PROJECT.name}/figures"

# The paper's column is 252 pt wide (IEEEtran, conference). The redraw is 6.4 in wide at matplotlib's
# 10 pt type, which keeps the paper's ratio of type to width; marks and lines scale by the same factor.
FIG_W = 6.4
K = FIG_W * 72 / 252

# ── The paper's pgfplots source ─────────────────────────────────────────

FIG_TEX = "paper/sections/bark.tex"
FIG_LABEL = "fig:bark"
DATA_TEX = "paper/plot_bark.tex"
CSV = "hw13_experiments/measures/bark_clips.csv"
PGF_GRAY = "#808080"  # xcolor's gray (50% black)
NUM = r"[-+0-9.eE]+"


def tex_defs(path):
    text = (PROJECT / path).read_text(encoding="utf-8")
    return dict(re.findall(r"\\def\\(\w+)\{([^}]*)\}", text))


def tex_coords(s):
    return np.array([[float(a), float(b)] for a, b in re.findall(rf"\(({NUM}),({NUM})\)", s)], dtype=float)


def figure_env(path, label):
    text = (PROJECT / path).read_text(encoding="utf-8")
    for env in re.findall(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", text, flags=re.S):
        if f"\\label{{{label}}}" in env:
            return env
    raise SystemExit(f"{path}: no figure labeled {label}")


def axis_options(env):
    body = re.search(r"\\begin\{axis\}\[(.*?)\]\s*\n\\addplot", env, flags=re.S).group(1)
    opts = {k: float(v) for k, v in re.findall(rf"\b(xmin|xmax|ymin|ymax)=({NUM})", body)}
    for key in ("xlabel", "ylabel"):
        opts[key] = re.search(rf"\b{key}=\{{(.*?)\}}", body).group(1)
    return opts


def addplots(env):
    """Each \\addplot's options and what it plots, in order."""
    out = []
    for opts, what in re.findall(r"\\addplot\[(.*?)\]\s*(coordinates\s*\{\\\w+\}|\{[^;]*\})\s*;", env):
        o = [x.strip() for x in opts.split(",")]
        d = {"only_marks": "only marks" in o, "color": next(c for c in ("black", "gray") if c in o),
             "dashed": "dashed" in o, "thick": "thick" in o}
        m = re.search(r"mark=([^,\]]+)", opts)
        d["mark"] = m.group(1).strip() if m else None
        m = re.search(rf"mark size=({NUM})pt", opts)
        d["mark_size_pt"] = float(m.group(1)) if m else None
        m = re.search(rf"domain=({NUM}):({NUM})", opts)
        d["domain"] = (float(m.group(1)), float(m.group(2))) if m else None
        m = re.search(r"samples=(\d+)", opts)
        d["samples"] = int(m.group(1)) if m else None
        c = re.match(r"coordinates\s*\{\\(\w+)\}", what)
        d["coords"] = c.group(1) if c else None
        d["expr"] = None if c else what.strip()[1:-1].strip()
        out.append(d)
    return out


def legend_entries(env):
    return [x.strip() for x in re.search(r"\\legend\{(.*?)\}", env).group(1).split(",")]


def paper_figure():
    """Everything the pgfplots figure draws, read from the paper's source."""
    env = figure_env(FIG_TEX, FIG_LABEL)
    defs = tex_defs(DATA_TEX)
    plots = addplots(env)
    for p in plots:
        if p["coords"]:
            p["xy"] = tex_coords(defs[p["coords"]])
        else:
            # a straight line, \barkIcpt + \barkSlope*x, sampled as pgfplots samples it
            m = re.fullmatch(r"\\(\w+)\s*\+\s*\\(\w+)\s*\*\s*x", p["expr"])
            icpt, slope = float(defs[m.group(1)]), float(defs[m.group(2)])
            x = np.linspace(p["domain"][0], p["domain"][1], p["samples"])
            p["xy"] = np.column_stack([x, icpt + slope * x])
            p["line"] = {"intercept": icpt, "slope": slope}
    return {"axis": axis_options(env), "plots": plots, "legend": legend_entries(env)}


def from_csv():
    """The same coordinates and fit, recomputed from bark_clips.csv the way paper/make_numbers.py
    computes them, as the strings it writes into plot_bark.tex."""
    rows = list(csv.DictReader(open(PROJECT / CSV, encoding="utf-8")))
    for r in rows:
        r["dur"] = round(float(r["duration_sec"]) * 24000) / 24000
        r["t"] = float(r["generation_time_sec"])
    first = next(r for r in rows if r["first_call"] == "True")
    seen, distinct, repeat = {first["md5"]}, [], []
    for r in sorted(rows, key=lambda r: r["timestamp"]):
        if r["first_call"] == "True":
            continue
        (repeat if r["md5"] in seen else distinct).append(r)
        seen.add(r["md5"])
    rest = [r for r in rows if r["first_call"] != "True"]
    x, y = np.array([r["dur"] for r in rest]), np.array([r["t"] for r in rest])
    mx, my = x.mean(), y.mean()
    slope = float(((x - mx) * (y - my)).sum() / ((x - mx) ** 2).sum())
    c = lambda sel: " ".join(f"({r['dur']:.4f},{r['t']:.3f})" for r in sel)
    return {"barkDistinct": c(distinct), "barkRepeat": c(repeat), "barkFirst": c([first]),
            "barkIcpt": f"{my - slope * mx:.4f}", "barkSlope": f"{slope:.4f}", "n_rows": len(rows)}


MARKS = {"*": ("o", True), "o": ("o", False), "x": ("x", None), "square*": ("s", True)}
COLORS = {"black": "#000000", "gray": PGF_GRAY}


def draw(fig_spec):
    import matplotlib.pyplot as plt

    a = fig_spec["axis"]
    fig, ax = plt.subplots(figsize=(FIG_W, 3.2), layout="constrained")
    for p, label in zip(fig_spec["plots"], fig_spec["legend"]):
        color = COLORS[p["color"]]
        lw = (0.8 if p["thick"] else 0.4) * K
        kw = {"color": color, "label": label, "linewidth": lw, "clip_on": True}
        if p["only_marks"]:
            kw["linestyle"] = "none"
        elif p["dashed"]:
            kw["linestyle"] = (0, (3 * K / lw, 3 * K / lw))  # pgfplots' dashed: 3 pt on, 3 pt off
        if p["mark"]:
            marker, filled = MARKS[p["mark"]]
            r = p["mark_size_pt"] * K
            kw.update(marker=marker, markersize=2 * r, markeredgewidth=lw, markeredgecolor=color,
                      markerfacecolor=color if filled else "none")
        ax.plot(p["xy"][:, 0], p["xy"][:, 1], **kw)
    ax.set_xlim(a["xmin"], a["xmax"])
    ax.set_ylim(a["ymin"], a["ymax"])
    # pgfplots' own ticks for these ranges
    ax.set_xticks(np.arange(a["xmin"], a["xmax"] + 1, 2))
    ax.set_yticks(np.arange(a["ymin"], a["ymax"], 10))
    ax.set_xlabel(a["xlabel"])
    ax.set_ylabel(a["ylabel"])
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.98), borderaxespad=0, frameon=False)
    return fig


def scope_check(env, cap, fig_spec, modeled=()):
    """What else the paper's figure sets that the redraw must match: no axis option this redraw doesn't
    model (ticks, scales, log bases), every \\addplot read, and each plot's marks and line style."""
    import hashlib
    body = re.search(r"\\begin\{axis\}\[(.*?)\]\s*\n\\addplot", env, flags=re.S).group(1)
    found = set(re.findall(r"\b(xtick|ytick|xticklabels|yticklabels|xmode|ymode|log basis x|log basis y)\s*=", body))
    unmodeled = sorted(found - set(modeled))
    marks = []
    for s, p in zip(cap["series"], fig_spec["plots"]):
        want_marker = MARKS[p["mark"]][0] if p["mark"] else "None"
        want_style = "None" if p["only_marks"] else "--" if p["dashed"] else "-"
        marks.append(s["marker"] == want_marker and s["linestyle"] == want_style)
    return {"figure_env_sha256": hashlib.sha256(env.encode("utf-8")).hexdigest(),
            "addplots_read": env.count("\\addplot") == len(fig_spec["plots"]),
            "unmodeled_axis_options": unmodeled,
            "marks_and_line_styles_same": all(marks) and len(marks) == len(fig_spec["plots"])}


CHECKS = []


def check_against_paper(fig, fig_spec):
    """The figure's plotted arrays, limits, labels, and legend, against the paper's source; and the
    paper's coordinates against the CSV."""
    cap = S.capture(fig)[0]
    a = fig_spec["axis"]
    series = []
    for s, p, label in zip(cap["series"], fig_spec["plots"], fig_spec["legend"]):
        ok = s["kind"] == "line" and s["label"] == label and s["n"] == len(p["xy"]) and s["hash"] == S._h(p["xy"])
        series.append({"label": label, "points": s["n"], "hash": s["hash"], "same_as_paper": ok})
    defs, recomputed = tex_defs(DATA_TEX), from_csv()
    csv_same = all(defs[k] == recomputed[k] for k in ("barkDistinct", "barkRepeat", "barkFirst", "barkIcpt", "barkSlope"))
    result = {
        "paper_source": f"{FIG_TEX} (figure {FIG_LABEL}) and {DATA_TEX}",
        "series": series,
        "series_count_same": len(cap["series"]) == len(fig_spec["plots"]) == len(fig_spec["legend"]),
        "axis_same": cap["xlim"] == [a["xmin"], a["xmax"]] and cap["ylim"] == [a["ymin"], a["ymax"]]
                     and cap["xlabel"] == a["xlabel"] and cap["ylabel"] == a["ylabel"],
        "legend_same": cap.get("legend") == fig_spec["legend"],
        "paper_coordinates_same_as_csv": csv_same,
        "csv_rows": recomputed["n_rows"],
    }
    result.update(scope_check(figure_env(FIG_TEX, FIG_LABEL), cap, fig_spec, modeled=()))
    result["arrays_same_as_paper"] = all(s["same_as_paper"] for s in series) and result["series_count_same"] \
        and result["axis_same"] and result["legend_same"] and result["addplots_read"] \
        and not result["unmodeled_axis_options"] and result["marks_and_line_styles_same"]
    if not (result["arrays_same_as_paper"] and csv_same):
        raise SystemExit(f"paper-fig4 differs from the paper's source: {result}")
    CHECKS.append(result)


def run(tmp):
    fig_spec = paper_figure()
    fig = draw(fig_spec)
    check_against_paper(fig, fig_spec)
    fig.savefig(tmp / "paper-fig4.png", dpi=200, bbox_inches="tight", pad_inches=0.04)


ACCENT = "first copy of a file"


def accent_series(fig, th):
    """The calls the fit describes, each a clip made for the first time, take the chapter's ink."""
    for ax in fig.axes:
        lines = [ln for ln in ax.lines if ln.get_label() == ACCENT]
        leg = ax.get_legend()
        if leg is not None:
            lines += [h for h, t in zip(leg.legend_handles, leg.get_texts()) if t.get_text() == ACCENT]
        for ln in lines:
            ln.set_color(th["accent"])
            ln.set_markeredgecolor(th["accent"])
            ln.set_markerfacecolor(th["accent"])


FIGURES = {
    "paper-fig4.png": {
        "stem": "paper-fig4",
        # pgfplots' black takes the book's ink (by the module's base map) and its gray the second gray.
        "cmap": {PGF_GRAY: "s2"},
        "after": accent_series,
        "committed": f"{SHOWN}/paper-fig4.png",
        "source": f"{FIG_TEX} (figure {FIG_LABEL}, pgfplots), redrawn in make_site_figures.py",
        "data": [DATA_TEX, CSV],
        "note": "The paper's Fig. 4, redrawn from the coordinates its pgfplots figure plots: the same points, "
                "fit line (pgfplots samples it at x = 0 and 16), axis ranges, ticks, marks (filled dots, open "
                "circles, a cross, a dashed line), and legend. The paper's main marks, the 17 clips made for "
                "the first time, take the chapter's ink: they are most of the 28 calls after the first that "
                "the chapter's fit describes (2.31 s per second of audio). Repeated files and the line keep "
                "the paper's gray, and the first call, black in the paper, takes the book's ink. The box's "
                "top and right sides are left off, as in the book's other charts. The shown figure is a "
                "pgfplots render, so a pixel comparison with this redraw does not apply.",
    },
}

PICTURES = [
    ("paper-fig1.png",
     "The paper's Fig. 1 (paper/sections/scale.tex, figure fig:defaults): two crops of "
     "hw13_reports/figures/exp1_baseline_gallery.png, the two default images at seed 42. Generated images, "
     "kept as they are on a mat."),
    ("paper-fig2.jpg",
     "The paper's Fig. 2 (paper/sections/scale.tex, figure fig:grid): the rows of "
     "hw13_reports/figures/ga18b_scale_sweep_grid.png, rearranged into three columns with the scale beside "
     "each row. Generated images, kept as they are on a mat."),
]

# The chapter's markers also name the paper's Fig. 3 (the scale sweeps), which the page shows as live
# plates, not as an image, so it has no site figure here.


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--preview", help="folder for PNG previews of each variant (outside the repository)")
    a = p.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    entries, fonts = S.render_charts(REPO, PROJECT, CHAPTER, FIGURES, run, HERE, a.preview)
    if len(CHECKS) != 3 or any(c != CHECKS[0] for c in CHECKS):
        raise SystemExit("the three runs' checks against the paper differ")
    for e in entries:
        e["kind"] = "pgfplots chart"
        pixel = e["check"]["plain_rerun_vs_committed"]
        e["check"]["plain_rerun_vs_committed"] = {
            "applies": False, "why": "the shown figure is the paper's pgfplots drawing; this is a matplotlib redraw",
            "sizes": {"committed": pixel.get("committed"), "redraw": pixel.get("rerun")} if pixel else None}
        e["check"]["against_paper"] = CHECKS[0]
        e["roles"] = {"#000000": "ink", **e["roles"], f"series '{ACCENT}'": "accent"}
    for name, why in PICTURES:
        entries.append(S.picture_entry(PROJECT, f"{SHOWN}/{name}", Path(name).stem, CHAPTER, HERE, why,
                                       a.preview))
    order = ["paper-fig1", "paper-fig2", "paper-fig4"]
    entries.sort(key=lambda e: order.index(e["name"]))
    path = S.write_manifest(HERE, PROJECT.name, CHAPTER, entries, fonts,
                            f"{PROJECT.name}/figures/site/make_site_figures.py")
    for e in entries:
        o = e["outputs"]
        ok = e["check"].get("arrays_same_as_plain_run", e["check"].get("pixels_kept"))
        extra = f"; same as paper: {e['check']['against_paper']['arrays_same_as_paper']}" if "against_paper" in e["check"] else ""
        print(f"{e['name']} ({e['kind']}): {o['light']['format']} {o['light']['bytes'] // 1024} KB, "
              f"{o['dark']['format']} {o['dark']['bytes'] // 1024} KB; check: {ok}{extra}")
    print("wrote", path.relative_to(REPO))


if __name__ == "__main__":
    main()
