"""Draw the chapter page's figures in the course book's style, light and dark.

The two charts: runs hw15_scripts/implementation_scripts/hw15_figure_gen.py, unchanged, three times on a
copy of hw15_experiments/ (the script finds its data and its output folder from its own location, so the
copy holds the script too), catching each chart at savefig: once as it is, and once each in the book's
light and dark styles. The script's other figures and its figure_map.csv go only to the copy, which is
deleted afterward. Writes <name>.light.svg and <name>.dark.svg (or .webp) beside this file; the styled
charts must plot the same arrays as the plain run.

The MusicLDM check figure is drawn from WAVs that are not in the repository, so it is kept as a picture:
its pixels are set unchanged on a mat for each theme.

Also writes manifest.json with each figure's source, data, and checks. Nothing else in the repository
is written.

Usage, from the repository root:
    python latent-diffusion-audio-music-study/figures/site/make_site_figures.py [--preview DIR]
"""
import sys

sys.dont_write_bytecode = True  # the study's code runs here; write no bytecode beside it

import argparse  # noqa: E402
import os  # noqa: E402
import runpy  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
REPO = PROJECT.parent
sys.path.insert(0, str(HERE))
import site_style as S  # noqa: E402

CHAPTER = "VII"
SCRIPT = "hw15_scripts/implementation_scripts/hw15_figure_gen.py"
EXPERIMENTS = "hw15_experiments"
FIGS = "hw15_reports/figures"


def grid_behind_bars(fig, th):
    """The bar chart's grid lines, drawn over the bars in the original, go behind them."""
    for ax in fig.axes:
        ax.set_axisbelow(True)


def spec(stem, cmap, source, data, note=None, after=None):
    return {"stem": stem, "cmap": cmap, "committed": f"{FIGS}/{stem}.png", "source": source,
            "data": data, "note": note, "after": after}


GROUP_A = f"{EXPERIMENTS}/group_a_audio_diffusion"
# set_pipeline_labels reads every experiment CSV for the run dates in the legend labels.
LABEL_DATA = [GROUP_A, f"{EXPERIMENTS}/group_b_duration_seed_cross"]

FIGURES = {
    # One color per prompt (matplotlib's default cycle). Techno, the brightest prompt for AudioLDM 2 and
    # AudioLDM, takes the chapter's ink; ambient synth, AudioLDM 2's darkest, the book's ink; the other
    # three take grays chosen so that neighboring bars differ.
    "exp4_prompt_spectral_centroid.png": spec(
        "exp4_prompt_spectral_centroid",
        {"#d62728": "accent",  # Techno
         "#ff7f0e": "s1",      # Ambient synth
         "#1f77b4": "s2",      # Music
         "#9467bd": "s3",      # Jazz piano
         "#2ca02c": "s4"},     # Rock guitar
        f"{SCRIPT} (gen_exp4_figures, create_grouped_bar_chart)",
        [f"{GROUP_A}/exp4_prompt_variation/exp4_prompt_variation.csv", *LABEL_DATA],
        "Techno uses the chapter's ink, ambient synth uses the book's ink, and Music, jazz piano, and rock "
        "guitar each use a different gray; bar outlines and value labels take the book's ink, and the grid "
        "lines go behind the bars. "
        "The other experiment CSVs are read only for the run dates in the pipeline labels.",
        grid_behind_bars),
    # One color per pipeline. The text reads AudioLDM 2's rise most closely, so it takes the chapter's ink.
    "exp3_guidance_spectral_centroid.png": spec(
        "exp3_guidance_spectral_centroid",
        {"#2f6fed": "accent",  # AudioLDM 2
         "#e74c3c": "s1",      # AudioLDM
         "#2ecc71": "s2"},     # MusicLDM
        f"{SCRIPT} (gen_exp3_figures, create_sweep_line_plot)",
        [f"{GROUP_A}/exp3_guidance_scale/exp3_guidance_scale.csv", *LABEL_DATA],
        "AudioLDM 2 takes the chapter's ink, AudioLDM the book's ink, and MusicLDM gray; each band keeps its "
        "line's color at the original 15% opacity. The other experiment CSVs are read only for the run dates "
        "in the pipeline labels."),
}

PICTURE = ("hw15_experiments/musicldm_rerun/analysis/musicldm_fix_check.png", "musicldm_fix_check",
           "Kept as a picture: hw15_scripts/implementation_scripts/musicldm_rerun_analysis.py "
           "(draw_check_figure) draws it from the rerun's WAVs and the April 2026 run's WAVs, and neither set "
           "is in the repository.")


def run(tmp):
    """Run hw15_figure_gen.py as a script from a copy of the project's script and experiment folders
    under tmp, so its output folder (hw15_reports/figures/) is the copy's."""
    copy = tmp / "project"
    shutil.copytree(PROJECT / EXPERIMENTS, copy / EXPERIMENTS)
    (copy / SCRIPT).parent.mkdir(parents=True)
    shutil.copy2(PROJECT / SCRIPT, copy / SCRIPT)
    assert S.sha256_file(copy / SCRIPT) == S.sha256_file(PROJECT / SCRIPT)
    argv, cwd = sys.argv, os.getcwd()
    sys.argv = [str(copy / SCRIPT)]
    os.chdir(tmp)
    try:
        runpy.run_path(str(copy / SCRIPT), run_name="__main__")
    finally:
        sys.argv = argv
        os.chdir(cwd)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--preview", help="folder for PNG previews of each variant (outside the repository)")
    a = p.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    # the style module's temporary folders (font instances, the three runs) go under one folder,
    # removed at the end
    work = tempfile.mkdtemp(prefix="site-figures-run-")
    tempfile.tempdir = work
    try:
        entries, fonts = S.render_charts(REPO, PROJECT, CHAPTER, FIGURES, run, HERE, a.preview)
        script_sha = S.sha256_file(PROJECT / SCRIPT)
        for e in entries:
            e["source_sha256"] = script_sha
        src, stem, why = PICTURE
        entries.insert(0, S.picture_entry(PROJECT, src, stem, CHAPTER, HERE, why, a.preview))
        path = S.write_manifest(HERE, PROJECT.name, CHAPTER, entries, fonts,
                                f"{PROJECT.name}/figures/site/make_site_figures.py")
    finally:
        tempfile.tempdir = None
        shutil.rmtree(work, ignore_errors=True)
    for e in entries:
        o = e["outputs"]
        check = (f"arrays same: {e['check']['arrays_same_as_plain_run']} ({e['check']['series']} series); "
                 f"plain rerun vs committed: {e['check']['plain_rerun_vs_committed']}"
                 if e["kind"] == "chart" else f"pixels kept: {e['check']['pixels_kept']}")
        print(f"{e['name']}: {o['light']['format']} {o['light']['bytes'] // 1024} KB, "
              f"{o['dark']['format']} {o['dark']['bytes'] // 1024} KB; {check}")
    print("wrote", path.relative_to(REPO))


if __name__ == "__main__":
    main()
