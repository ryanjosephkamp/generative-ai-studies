"""Draw the chapter page's figures in the course book's style, light and dark.

The page shows two figures:

- topk_vs_similarity.png, drawn by the March experiment's own plotting function
  (hw11_scripts/experiment_runner.py, _fig_topk_vs_similarity) from the 2021 proposal's sweep results.
  That function runs here unchanged on the committed CSV, three times (as it is, then in the book's
  light and dark styles), catching the figure at savefig. The function needs no models: the model
  loaders that experiment_runner.py imports are replaced by empty names, and nothing is loaded or
  downloaded.
- paper-fig3.png, the paper's Fig. 3, which the paper draws with pgfplots (paper/sections/timing.tex,
  figure fig:time) from the coordinates in paper/plot_time.tex. It is redrawn here with matplotlib,
  keeping the paper's axis ranges, ticks, marks, and legend, and every plotted array is checked
  against the coordinates parsed from the paper's source.

Writes <name>.light.svg and <name>.dark.svg (or .webp) beside this file, and manifest.json with each
figure's source, data, and checks. Nothing else in the repository is written.

Usage, from the repository root:
    python rag-oat-study/figures/site/make_site_figures.py [--preview DIR]
"""
import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import types  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
REPO = PROJECT.parent
sys.path.insert(0, str(HERE))
import site_style as S  # noqa: E402

CHAPTER = "XII"
SHOWN = f"../docs/{PROJECT.name}/figures"

# ── topk_vs_similarity: the March plotting code, unchanged ──────────────

MARCH = "hw11_experiments/full_exp_colab/exp_20260314_184951/The-AI-Act"
MARCH_CSV = f"{MARCH}/sweep_results_The-AI-Act.csv"


def import_experiment_runner():
    """hw11_scripts.experiment_runner, with the model code it imports (rag_pipeline: torch,
    LangChain, Sentence Transformers, and Transformers) replaced by unused names."""
    sys.path.insert(0, str(PROJECT))
    if "hw11_scripts.rag_pipeline" not in sys.modules:
        stub = types.ModuleType("hw11_scripts.rag_pipeline")

        def unavailable(*a, **k):
            raise RuntimeError("models are not loaded when drawing figures")

        stub.RAGPipeline = stub.load_embedding_model = stub.load_llm_pipeline = unavailable
        sys.modules["hw11_scripts.rag_pipeline"] = stub
    from hw11_scripts import experiment_runner
    return experiment_runner


def run_topk(tmp):
    import matplotlib
    import matplotlib.pyplot as plt
    import pandas as pd

    er = import_experiment_runner()
    df = pd.read_csv(PROJECT / MARCH_CSV)
    # The plotting code applies seaborn's darkgrid style, which names its own font family. The family in
    # force when the run starts (matplotlib's default for the plain run, the book's face for the styled
    # runs) is kept after the style is applied; for the plain run, the two are the same.
    keep = {"font.family": list(matplotlib.rcParams["font.family"])}
    use = plt.style.use

    def style_use(style):
        use(style)
        matplotlib.rcParams.update(keep)

    plt.style.use = style_use
    try:
        er._fig_topk_vs_similarity(df, er.QUERIES, tmp / "topk_vs_similarity.png")
    finally:
        plt.style.use = use
    if (tmp / "topk_vs_similarity.png").exists():  # the plain run writes its rerun here
        NEAR.append(near_compare(PROJECT / MARCH / "topk_vs_similarity.png", tmp / "topk_vs_similarity.png"))


NEAR = []


def near_compare(committed, rerun, reach=1, tol=8):
    """The share of the rerun's pixels with no pixel within `reach` px in the committed PNG that matches
    within `tol` levels: a shift of up to one pixel is not counted as a difference."""
    from PIL import Image
    a = np.asarray(Image.open(committed).convert("RGB"), dtype=np.int16)
    b = np.asarray(Image.open(rerun).convert("RGB"), dtype=np.int16)
    h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
    a, b = a[:h, :w], b[:h, :w]
    pad = np.pad(a, ((reach, reach), (reach, reach), (0, 0)), mode="edge")
    best = np.full((h, w), 255, dtype=np.int16)
    for dy in range(2 * reach + 1):
        for dx in range(2 * reach + 1):
            best = np.minimum(best, np.abs(pad[dy:dy + h, dx:dx + w] - b).max(axis=2))
    off = best > tol
    same = np.abs(a - b).max(axis=2)
    return {"compared_px": [w, h], "shift_allowed_px": reach,
            "pixels_differing_pct": round(float(off.mean() * 100), 3),
            "same_position_pixels_differing_pct": round(float((same > 0).mean() * 100), 3),
            "same_position_pixels_differing_over_8_levels_pct": round(float((same > tol).mean() * 100), 3)}


def transparent_plot_area(fig, th):
    """The darkgrid panel (#eaeaf2) gives way to the page: the plot area is transparent, and its grid
    takes the book's hairline."""
    for ax in fig.axes:
        ax.patch.set_facecolor("none")


# ── paper-fig3: the paper's pgfplots figure, redrawn ────────────────────

# The paper's column is 252 pt wide (IEEEtran, conference). The redraw is 6.4 in wide at matplotlib's
# 10 pt type, which keeps the paper's ratio of type to width; marks and lines scale by the same factor.
FIG_W = 6.4
K = FIG_W * 72 / 252
FIG_TEX = "paper/sections/timing.tex"
FIG_LABEL = "fig:time"
DATA_TEX = "paper/plot_time.tex"
MAIN_TEX = "paper/main.tex"
PGF_GRAY = "#808080"  # xcolor's gray (50% black)
NUM = r"[-+0-9.eE]+"


def tex_defs(path):
    text = (PROJECT / path).read_text(encoding="utf-8")
    return dict(re.findall(r"\\def\\(\w+)\{([^}]*)\}", text))


def tex_coords(s):
    return np.array([[float(a), float(b)] for a, b in re.findall(rf"\(({NUM}),({NUM})\)", s)], dtype=float)


def tex_text(s):
    """A label's text: the paper's own macros (\\tk) expanded, \\texttt dropped, \\_ unescaped."""
    macros = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", (PROJECT / MAIN_TEX).read_text(encoding="utf-8")))
    s = re.sub(r"\\(\w+)", lambda m: macros.get(m.group(1), m.group(0)), s)
    s = re.sub(r"\\texttt\{(.*?)\}", r"\1", s)
    return s.replace(r"\_", "_").strip()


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
        opts[key] = tex_text(re.search(rf"\b{key}=\{{(.*?)\}}", body).group(1))
    for key in ("xtick", "xticklabels"):
        m = re.search(rf"\b{key}=\{{(.*?)\}}", body)
        opts[key] = [x.strip() for x in m.group(1).split(",")] if m else None
    return opts


def addplots(env):
    """Each \\addplot's options and what it plots, in order."""
    out = []
    for opts, name in re.findall(r"\\addplot\[(.*?)\]\s*coordinates\s*\{\\(\w+)\}\s*;", env):
        o = [x.strip() for x in opts.split(",")]
        d = {"only_marks": "only marks" in o, "color": next(c for c in ("black", "gray") if c in o),
             "dashed": "dashed" in o, "thick": "thick" in o, "coords": name}
        m = re.search(r"mark=([^,\]]+)", opts)
        d["mark"] = m.group(1).strip() if m else None
        m = re.search(rf"mark size=({NUM})pt", opts)
        d["mark_size_pt"] = float(m.group(1)) if m else None
        out.append(d)
    if len(out) != env.count("\\addplot"):
        raise SystemExit(f"{FIG_TEX}: an \\addplot was not read")
    return out


def legend_entries(env):
    return [x.strip() for x in re.search(r"\\legend\{(.*?)\}", env).group(1).split(",")]


def paper_figure():
    """Everything the pgfplots figure draws, read from the paper's source."""
    env = figure_env(FIG_TEX, FIG_LABEL)
    defs = tex_defs(DATA_TEX)
    plots = addplots(env)
    for p in plots:
        p["xy"] = tex_coords(defs[p["coords"]])
    return {"axis": axis_options(env), "plots": plots, "legend": legend_entries(env)}


MARKS = {"*": ("o", True), "o": ("o", False), "x": ("x", None), "square*": ("s", True)}
COLORS = {"black": "#000000", "gray": PGF_GRAY}
Y_TICKS = [0, 5, 10]  # pgfplots' own ticks for 0 to 12


def draw(fig_spec):
    import matplotlib.pyplot as plt

    a = fig_spec["axis"]
    fig, ax = plt.subplots(figsize=(FIG_W, 2.8), layout="constrained")
    for p, label in zip(fig_spec["plots"], fig_spec["legend"]):
        color = COLORS[p["color"]]
        lw = (0.8 if p["thick"] else 0.4) * K
        kw = {"color": color, "label": label, "linewidth": lw}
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
    ax.set_xticks([float(v) for v in a["xtick"]], a["xticklabels"])
    ax.set_yticks(Y_TICKS)
    ax.set_xlabel(a["xlabel"])
    ax.set_ylabel(a["ylabel"])
    ax.legend(loc="upper left", bbox_to_anchor=(0.03, 0.97), borderaxespad=0, frameon=False)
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
    """The figure's plotted arrays, limits, ticks, labels, and legend, against the paper's source."""
    cap = S.capture(fig)[0]
    a = fig_spec["axis"]
    series = []
    for s, p, label in zip(cap["series"], fig_spec["plots"], fig_spec["legend"]):
        ok = s["kind"] == "line" and s["label"] == label and s["n"] == len(p["xy"]) and s["hash"] == S._h(p["xy"])
        series.append({"label": label, "points": s["n"], "hash": s["hash"], "same_as_paper": ok})
    result = {
        "paper_source": f"{FIG_TEX} (figure {FIG_LABEL}) and {DATA_TEX}",
        "series": series,
        "series_count_same": len(cap["series"]) == len(fig_spec["plots"]) == len(fig_spec["legend"]),
        "axis_same": cap["xlim"] == [a["xmin"], a["xmax"]] and cap["ylim"] == [a["ymin"], a["ymax"]]
                     and cap["xticks"] == [float(v) for v in a["xtick"]]
                     and cap["xticklabels"] == a["xticklabels"]
                     and cap["xlabel"] == a["xlabel"] and cap["ylabel"] == a["ylabel"],
        "legend_same": cap.get("legend") == fig_spec["legend"],
    }
    result.update(scope_check(figure_env(FIG_TEX, FIG_LABEL), cap, fig_spec, modeled=('xtick', 'xticklabels')))
    result["arrays_same_as_paper"] = all(s["same_as_paper"] for s in series) and result["series_count_same"] \
        and result["axis_same"] and result["legend_same"] and result["addplots_read"] \
        and not result["unmodeled_axis_options"] and result["marks_and_line_styles_same"]
    if not result["arrays_same_as_paper"]:
        raise SystemExit(f"paper-fig3 differs from the paper's source: {result}")
    CHECKS.append(result)


def run_time(tmp):
    fig_spec = paper_figure()
    fig = draw(fig_spec)
    check_against_paper(fig, fig_spec)
    fig.savefig(tmp / "paper-fig3.png", dpi=200, bbox_inches="tight", pad_inches=0.04)


def run(tmp):
    import matplotlib

    # the March code's style settings (seaborn's darkgrid, its figure size and dpi) end with its figure
    with matplotlib.rc_context():
        run_topk(tmp)
    run_time(tmp)


# ── The figures ─────────────────────────────────────────────────────────

FIGURES = {
    "topk_vs_similarity.png": {
        "stem": "topk_vs_similarity",
        # seaborn's "muted" palette, one color per query, and the darkgrid style's text and panel
        "cmap": {"#4878d0": "accent",  # Q1: Prohibited practices
                 "#ee854a": "s1",      # Q2: High-risk requirements
                 "#6acc64": "s2",      # Q3: Transparency
                 "#262626": "ink", "#eaeaf2": "paper"},
        "after": transparent_plot_area,
        "committed": f"{MARCH}/topk_vs_similarity.png",
        "source": "hw11_scripts/experiment_runner.py (_fig_topk_vs_similarity)",
        "data": [MARCH_CSV],
        "note": None,  # filled in from the plain rerun's comparison below
    },
    "paper-fig3.png": {
        "stem": "paper-fig3",
        # pgfplots' black (H100) takes the book's ink by the module's base map; its gray (CPU) the accent
        "cmap": {PGF_GRAY: "accent"},
        "committed": f"{SHOWN}/paper-fig3.png",
        "source": f"{FIG_TEX} (figure {FIG_LABEL}, pgfplots), redrawn in make_site_figures.py",
        "data": [DATA_TEX, MAIN_TEX],
        "note": "The paper's Fig. 3, redrawn from the coordinates its pgfplots figure plots: the same means, "
                "axis ranges, equally spaced top_k positions with the paper's tick labels, marks (filled "
                "squares for the CPU, filled dots for the H100), lines, and legend. Each point is a mean over "
                "nine runs (three documents, three queries) from that machine's March sweep files, written "
                "into paper/plot_time.tex by paper/make_numbers.py; the check is against that file. The CPU takes the chapter's ink, "
                "since the chapter's text is about the CPU slowing as the context grows while the H100 "
                "doesn't; the H100, black in the paper, takes the book's ink. The x label top_k is set in "
                "the chart's face rather than the paper's typewriter face, and the box's top and right sides "
                "are left off, as in the book's other charts. The shown figure is a pgfplots render, so a "
                "pixel comparison with this redraw does not apply.",
    },
}

TOPK_NOTE = ("Drawn by the March plotting function itself, unchanged, on the committed CSV; the model code "
             "that experiment_runner.py imports is not loaded. Q1 (prohibited practices, the course script's "
             "own query) takes the chapter's ink, Q2 takes the book's ink, and Q3 takes the gray; the bands "
             "keep the code's 15% opacity. The darkgrid panel gives way to a transparent plot area with the "
             "book's hairline grid. {rerun}")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--preview", help="folder for PNG previews of each variant (outside the repository)")
    a = p.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    entries, fonts = S.render_charts(REPO, PROJECT, CHAPTER, FIGURES, run, HERE, a.preview)
    if len(CHECKS) != 3 or any(c != CHECKS[0] for c in CHECKS):
        raise SystemExit("the three runs' checks against the paper differ")
    for e in entries:
        if e["name"] == "paper-fig3":
            e["kind"] = "pgfplots chart"
            pixel = e["check"]["plain_rerun_vs_committed"]
            e["check"]["plain_rerun_vs_committed"] = {
                "applies": False,
                "why": "the shown figure is the paper's pgfplots drawing; this is a matplotlib redraw",
                "sizes": {"committed": pixel.get("committed"), "redraw": pixel.get("rerun")} if pixel else None}
            e["check"]["against_paper"] = CHECKS[0]
            e["roles"] = {"#000000": "ink", **e["roles"]}
        else:
            e["shown"] = {"path": f"{SHOWN}/{e['shown_as']}", "sha256": S.sha256_file(PROJECT / SHOWN / e["shown_as"]),
                          "same_as_committed": S.sha256_file(PROJECT / SHOWN / e["shown_as"]) == e["committed"]["sha256"]}
            if len(NEAR) != 1:
                raise SystemExit("the plain rerun of topk_vs_similarity was not compared")
            e["check"]["plain_rerun_vs_committed"]["within_one_pixel"] = NEAR[0]
            e["note"] = TOPK_NOTE.format(rerun=rerun_note(e["check"]["plain_rerun_vs_committed"]))
    path = S.write_manifest(HERE, PROJECT.name, CHAPTER, entries, fonts,
                            f"{PROJECT.name}/figures/site/make_site_figures.py")
    for e in entries:
        o = e["outputs"]
        extra = f"; same as paper: {e['check']['against_paper']['arrays_same_as_paper']}" if "against_paper" in e["check"] else ""
        print(f"{e['name']} ({e['kind']}): {o['light']['format']} {o['light']['bytes'] // 1024} KB, "
              f"{o['dark']['format']} {o['dark']['bytes'] // 1024} KB; arrays same: "
              f"{e['check']['arrays_same_as_plain_run']} ({e['check']['series']} series); "
              f"plain rerun vs committed: {e['check']['plain_rerun_vs_committed']}{extra}")
    print("wrote", path.relative_to(REPO))


def rerun_note(px):
    """What the plain replay's comparison with the committed PNG measured."""
    if px.get("identical"):
        return "In the plain replay, the figure is pixel-identical to the committed PNG."
    size = (f"In the plain replay, the figure is {px['rerun'][0]} by {px['rerun'][1]} pixels against the "
            f"committed {px['committed'][0]} by {px['committed'][1]}" if not px["same_size"] else
            "In the plain replay, the figure is the committed PNG's size")
    near = px["within_one_pixel"]
    w, h = near["compared_px"]
    return (f"{size}. Over the {w} by {h} pixels both share, {near['same_position_pixels_differing_pct']}% "
            f"differ at the same position and {near['same_position_pixels_differing_over_8_levels_pct']}% by "
            f"more than 8 levels; matching each replay pixel to its nearest within one pixel of the committed "
            f"PNG, {near['pixels_differing_pct']}% differ by more than 8 levels. The committed PNG was written "
            "by matplotlib 3.10.0 (its metadata) and the replay by matplotlib 3.10.7 with another sans-serif "
            "font, which likely accounts for the difference; the pixel comparison can't by itself tell a "
            "rendering difference from a moved mark. The replay plots the committed CSV.")


if __name__ == "__main__":
    main()
