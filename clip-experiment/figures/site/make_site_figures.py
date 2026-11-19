"""Draw the chapter page's figures in the course book's style, light and dark.

Runs the study's own plotting functions (study/figures.py, fig2 to fig7) on the committed results
(study/results/) three times, catching each figure at savefig: once as it is, and once each in the
book's light and dark styles. Writes <name>.light.svg and <name>.dark.svg (or .webp) beside this file,
and manifest.json with each figure's source, data, and checks: the styled figures must plot the same
arrays as the plain run. Nothing else in the repository is written.

Figure 1 (the explainer) is kept as the committed picture, set on a mat: its probabilities come from
the per-draw scores (study/results/scores/draws_*.npz) and candidate sets
(study/results/candidates/sets.npz, strings.json), which the repository doesn't keep and which take the
CLIP models to rebuild.

Usage, from the repository root:
    python clip-experiment/figures/site/make_site_figures.py [--preview DIR]
"""
import argparse
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # importing the study's modules leaves no __pycache__ in the repository
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
REPO = PROJECT.parent
sys.path.insert(0, str(HERE))
import site_style as S  # noqa: E402

CHAPTER = "IX"
STUDY = PROJECT / "study"
RESULTS = "study/results"
FIGS = "study/results/figures"
SOURCE = "study/figures.py"

# figures.py's inks: text, secondary text, muted lines, and grid.
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
BASE = {INK: "ink", INK2: "ink2", MUTED: "axis", GRID: "grid"}
# figures.py's model colors.
B32, L14, OPENAI = "#2a78d6", "#eb6834", "#1baf7a"
# Where the models share axes: ViT-L/14 (LAION-2B), the model the chapter quotes throughout, takes the
# chapter's ink, OpenAI's ViT-L/14 the book's ink, and ViT-B/32 the gray. These three stay apart for
# color-blind readers in both themes (a strong gray beside the chapter's red did not). In Figure 4 the
# OpenAI rows then share the book's ink with the size-contrast rows, which were black; every row there
# is labeled.
MODELS = {L14: "accent", B32: "s2", OPENAI: "s1"}
# Where each panel shows one model (named in its title or row label): the model's own series is the
# colored one and the reference series are gray, as the figure's own title and the chapter say.
ONE_MODEL = {L14: "accent", B32: "accent", OPENAI: "accent"}


def spec(stem, cmap, data, fn, note=None):
    return {"stem": stem, "cmap": {**BASE, **cmap}, "committed": f"{FIGS}/{stem}.png",
            "source": f"{SOURCE} ({fn})", "data": data + ["study/config.json"], "note": note}


FIGURES = {
    "fig2_top1_by_level.png": spec(
        "fig2_top1_by_level", {**MODELS, MUTED: "ink3"},
        ["study/results/tables/level_means.csv", "study/results/scores/per_photo.csv"], "fig2_top1",
        "ViT-L/14 (LAION-2B) takes the chapter's ink, OpenAI's ViT-L/14 the book's ink, and ViT-B/32 "
        "(LAION-2B) the gray; the dashed chance line takes the tertiary ink, so it reads in both themes."),
    "fig3_margin_decomposition.png": spec(
        "fig3_margin_decomposition", {**ONE_MODEL, INK2: "s2"},
        ["study/results/tables/level_means.csv", "study/results/scores/per_photo.csv"], "fig3_margin",
        "Each panel is one model, and the figure's title reads the true caption as colored and the best "
        "distractor as gray, so every model's true-caption line takes the chapter's ink and the "
        "best-distractor lines the middle gray."),
    "fig4_level_differences.png": spec(
        # matplotlib's default first color is the legend's text-only entry (no line, no marker): never drawn
        "fig4_level_differences", {**MODELS, "#1f77b4": "ink"},
        ["study/results/tables/contrasts.csv", "study/results/scores/per_photo.csv"],
        "fig4_contrasts",
        "ViT-L/14 (LAION-2B) takes the chapter's ink, OpenAI's ViT-L/14 the book's ink, and ViT-B/32 "
        "(LAION-2B) the gray; the size-contrast rows stay in the book's ink, as they were black, and every "
        "row is labeled. "
        "#1f77b4 is matplotlib's default color on the legend's text-only entry, which draws no line or "
        "marker. The x axes keep the plain run's tick positions: with the book's font, tight_layout sizes "
        "the axes slightly differently, and matplotlib's automatic locator would otherwise pick other "
        "ticks (-0.02 against -0.01)."),
    "fig5_calibration.png": spec(
        "fig5_calibration", ONE_MODEL,
        ["study/results/tables/reliability.csv", "study/results/tables/calibration.csv",
         "study/results/tables/level_means.csv", "study/results/scores/per_photo.csv"], "fig5_calibration",
        "Each row is one model, named in its label, so every model's own series takes the chapter's ink "
        "and the null gap stays in the secondary text gray it was drawn in."),
    "fig6_replication.png": spec(
        "fig6_replication", {OPENAI: "accent", "#c9c8c2": "s2"},
        ["study/results/scores/ladder_summary.csv", "study/results/tables/replication_summary.json"],
        "fig6_replication",
        "The rewritten captions, whose result the chapter reports, take the chapter's ink; the original "
        "captions stay gray."),
    "fig7_temperature.png": spec(
        "fig7_temperature", {"#0d3b78": "accent", "#2a78d6": "s1", "#7aaee8": "ink2", "#bcd6f4": "axis"},
        ["study/results/tables/temperature_original_log.csv"], "fig7_temperature",
        "Scale 100, the logged run, takes the chapter's ink; scales 50, 25, and 10 take the book's ink, the "
        "secondary ink, and the axis gray, so the order from strongest to faintest is the original's in both "
        "themes, and the faintest still has at least 2.9:1 contrast with its paper."),
}

FIG1 = f"{FIGS}/fig1_explainer.png"
FIG1_NOTE = ("Kept as the committed picture: figures.py draws it from the per-draw scores "
             "(study/results/scores/draws_laion-l14.npz) and the candidate sets "
             "(study/results/candidates/sets.npz and strings.json), which the repository doesn't keep "
             "(.gitignore), and rebuilding them needs the CLIP ViT-L/14 (LAION-2B) model. The photo and "
             "the probability bars are shown as they were drawn, on a white ground.")


# The tick positions matplotlib chose for each axis in the plain run, by file name.
PLAIN_TICKS = {}


def ticks_as_plain(mode):
    """Wrap savefig so the styled runs keep the plain run's tick positions.

    The book's font has other metrics than DejaVu Sans, so tight_layout gives the axes slightly
    different sizes, and matplotlib's automatic tick locator can then pick a different number of
    ticks (Figure 4's x axes did: -0.02 against -0.01). Data and axis limits don't change. The plain
    run records each automatic axis's ticks; the styled runs fix those axes to the same positions
    before the figure is caught, so they show the committed figure's ticks."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import FixedLocator
    caught = Figure.savefig

    def savefig(fig, fname, *args, **kwargs):
        name = os.path.basename(str(fname))
        if mode == "plain":
            PLAIN_TICKS.setdefault(name, [(ax.get_xticks(), ax.get_yticks()) for ax in fig.axes])
        elif name in PLAIN_TICKS:
            for ax, (xt, yt) in zip(fig.axes, PLAIN_TICKS[name]):
                for axis, t in ((ax.xaxis, xt), (ax.yaxis, yt)):
                    if not isinstance(axis.get_major_locator(), FixedLocator):
                        axis.set_major_locator(FixedLocator(t))
        return caught(fig, fname, *args, **kwargs)

    Figure.savefig = savefig
    return lambda: setattr(Figure, "savefig", caught)


def run(tmp):
    """figures.run without Figure 1, on the committed results, saving under tmp."""
    import importlib
    import matplotlib
    import pandas as pd
    if str(STUDY) not in sys.path:
        sys.path.insert(0, str(STUDY))
    mode = Path(tmp).name
    # figures.py sets its rcParams when imported, so it is imported afresh for every run; in the styled
    # runs the book's font, which those rcParams would replace, is put back.
    family = matplotlib.rcParams["font.family"]
    sys.modules.pop("figures", None)
    figures = importlib.import_module("figures")
    if mode != "plain":
        matplotlib.rcParams["font.family"] = family
    import common
    cfg = common.load_config()
    out = str(PROJECT / RESULTS)
    fig_dir = str(Path(tmp) / "figures")
    pp = pd.read_csv(os.path.join(out, "scores", "per_photo.csv"))
    models = [m["key"] for m in cfg["models"] if m["key"] in set(pp.model)]
    log = lambda msg: None  # noqa: E731
    restore = ticks_as_plain(mode)
    try:
        figures.fig2_top1(cfg, out, fig_dir, models, log)
        figures.fig3_margin(cfg, out, fig_dir, models, log)
        figures.fig4_contrasts(cfg, out, fig_dir, models, log)
        figures.fig5_calibration(cfg, out, fig_dir, models, log)
        figures.fig6_replication(cfg, out, fig_dir, log)
        figures.fig7_temperature(cfg, out, fig_dir, log)
    finally:
        restore()


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--preview", help="folder for PNG previews of each variant (outside the repository)")
    a = p.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    picture = S.picture_entry(PROJECT, FIG1, "fig1_explainer", CHAPTER, HERE, FIG1_NOTE, a.preview,
                              shown_as="fig1_explainer.png")
    entries, fonts = S.render_charts(REPO, PROJECT, CHAPTER, FIGURES, run, HERE, a.preview)
    entries = [picture] + entries
    path = S.write_manifest(HERE, PROJECT.name, CHAPTER, entries, fonts,
                            f"{PROJECT.name}/figures/site/make_site_figures.py")
    for e in entries:
        o = e["outputs"]
        sizes = (f"{o['light']['format']} {o['light']['bytes'] // 1024} KB, "
                 f"{o['dark']['format']} {o['dark']['bytes'] // 1024} KB")
        if e["kind"] == "picture":
            print(f"{e['name']}: picture, {sizes}; pixels kept: {e['check']['pixels_kept']}")
        else:
            print(f"{e['name']}: {sizes}; arrays same: {e['check']['arrays_same_as_plain_run']} "
                  f"({e['check']['series']} series); plain rerun vs committed: "
                  f"{e['check']['plain_rerun_vs_committed']}")
    print("wrote", path.relative_to(REPO))


if __name__ == "__main__":
    main()
