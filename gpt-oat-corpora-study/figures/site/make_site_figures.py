"""Draw the chapter page's figures in the course book's style, light and dark.

Runs hw10_rerun/analyze.py on the committed results (hw10_rerun/results/) three times, catching each
figure at savefig: once as it is, and once each in the book's light and dark styles. Writes
<name>.light.svg and <name>.dark.svg (or .webp) beside this file, and manifest.json with each figure's
source, data, and checks: the styled figures must plot the same arrays as the plain run. Nothing else
in the repository is written.

Usage, from the repository root:
    python gpt-oat-corpora-study/figures/site/make_site_figures.py [--preview DIR]
"""
import sys

sys.dont_write_bytecode = True  # the study's modules are imported; write no bytecode beside them

import argparse  # noqa: E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
REPO = PROJECT.parent
sys.path.insert(0, str(HERE))
import site_style as S  # noqa: E402

CHAPTER = "XI"
RESULTS = "hw10_rerun/results"
FIGS = "hw10_rerun/analysis/figures"

# analyze.py's colors: one per text, and its two inks and grid. The chapter follows The War of the Worlds
# most closely (its overfitting, its sensitivity ranges, and its gap rising past 8), so it takes the chapter's
# ink; the King James Bible takes the book's ink and Tiny Shakespeare the gray, in every figure.
TEXT_ROLES = {"#1baf7a": "accent",  # The War of the Worlds
              "#eb6834": "s1",      # King James Bible
              "#2a78d6": "s2",      # Tiny Shakespeare
              "#0b0b0b": "ink", "#52514e": "ink2", "#e4e3df": "grid"}
SOURCE = "hw10_rerun/analyze.py (make_figures)"
# What analyze.py reads: the unit files (results/units/<run>/seed<k>/*.json), the three March CSVs,
# and design.py.
DATA = [f"{RESULTS}/units", "hw10_rerun/march", "hw10_rerun/design.py"]


def spec(stem, cmap=TEXT_ROLES, note=None):
    return {"stem": stem, "cmap": cmap, "committed": f"{FIGS}/{stem}.png", "source": SOURCE,
            "data": DATA, "note": note}


FIGURES = {
    "fig1_learning_curves.png": spec("fig1_learning_curves"),
    "fig2_sweeps.png": spec("fig2_sweeps"),
    "fig3_sensitivity_native.png": spec("fig3_sensitivity_native"),
    # Kendall's tau-b and Spearman's rho reuse the first two text colors.
    "fig4_rank_agreement_native.png": spec("fig4_rank_agreement_native",
                                           {**TEXT_ROLES, "#2a78d6": "accent", "#eb6834": "s1"},
                                           "Kendall's tau-b takes the chapter's ink and Spearman's rho the book's ink."),
    "fig5_gap_vs_passes.png": spec("fig5_gap_vs_passes"),
    "fig6_config_transfer.png": spec("fig6_config_transfer"),
    "fig7_old_vs_new.png": spec("fig7_old_vs_new"),
    "fig8_context_both_scores.png": spec("fig8_context_both_scores"),
}


def run(tmp):
    sys.path.insert(0, str(PROJECT / "hw10_rerun"))
    import analyze
    analyze.main(["--results", str(PROJECT / RESULTS), "--out", str(tmp / "analysis")])


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--preview", help="folder for PNG previews of each variant (outside the repository)")
    a = p.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    entries, fonts = S.render_charts(REPO, PROJECT, CHAPTER, FIGURES, run, HERE, a.preview)
    path = S.write_manifest(HERE, PROJECT.name, CHAPTER, entries, fonts,
                            f"{PROJECT.name}/figures/site/make_site_figures.py")
    for e in entries:
        o = e["outputs"]
        print(f"{e['name']}: {o['light']['format']} {o['light']['bytes'] // 1024} KB, "
              f"{o['dark']['format']} {o['dark']['bytes'] // 1024} KB; arrays same: "
              f"{e['check']['arrays_same_as_plain_run']} ({e['check']['series']} series); "
              f"plain rerun vs committed: {e['check']['plain_rerun_vs_committed']}")
    print("wrote", path.relative_to(REPO))


if __name__ == "__main__":
    main()
