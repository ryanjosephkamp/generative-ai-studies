"""Draw the chapter page's figures in the course book's style, light and dark.

Runs analysis/speech_analysis.py, unchanged, three times on a copy of the logged results
(hw13_experiments/ and hw14_experiments/, including the SpeechT5 WAVs the spectrogram figure reads),
catching each figure at savefig: once as it is, and once each in the book's light and dark styles.
The script writes its tables and figures into the copy, which is deleted afterward. Writes
<name>.light.svg and <name>.dark.svg (or .webp) beside this file, and manifest.json with each figure's
source, data, and checks: the styled figures must plot the same arrays as the plain run. Nothing else
in the repository is written.

Usage, from the repository root:
    python asr-tts-generativeaudio-study/figures/site/make_site_figures.py [--preview DIR]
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

CHAPTER = "VIII"
SCRIPT = "analysis/speech_analysis.py"
INPUTS = ["hw13_experiments", "hw14_experiments"]
FIGS = "analysis/figures"
SOURCE = f"{SCRIPT} (figures)"


def spec(stem, cmap, data, note=None):
    return {"stem": stem, "cmap": cmap, "committed": f"{FIGS}/{stem}.png", "source": SOURCE,
            "data": data, "note": note}


ASR_DATA = ["hw13_experiments/exp5_ga19b_asr/exp5_ga19b_asr.csv",
            "hw14_experiments/group_a_asr/exp2_shortform_asr/exp2_shortform_asr.csv",
            "hw14_experiments/group_a_asr/exp3_asr_sensitivity/exp3_asr_sensitivity.csv"]
EXP5_WAVS = [f"hw14_experiments/group_b_structured_tts/exp5_speecht5_tts/ga20f_exp5_hello_dog_{c}.wav"
             for c in ("helper_embedding", "zero_vector")]
EXP6_DATA = ["hw14_experiments/group_b_structured_tts/exp6_mms_tts/exp6_mms_tts.csv"]

FIGURES = {
    # Mean WER (dots) is the series the text reads off; its interval bars go gray and corpus WER (crosses)
    # takes the book's ink.
    "asr_models_wer.png": spec(
        "asr_models_wer",
        {"#1f4e79": "accent", "#7f9fbf": "s2", "#b03a2e": "s1"}, ASR_DATA,
        "Mean WER takes the chapter's ink, with gray interval bars, and corpus WER takes the book's ink."),
    # One color per model; markers and line styles (solid: assignment 13, dotted and dashed: assignment 14)
    # carry the rest, as in the original.
    "asr_speed_mismatch.png": spec(
        "asr_speed_mismatch",
        {"#b03a2e": "accent", "#1f4e79": "s1", "#6c6c6c": "s2"}, ASR_DATA,
        "Whisper-small's two runs take the chapter's ink, wav2vec 2.0's the book's ink, and SpeechT5 gray; "
        "markers and line styles are unchanged."),
    # Spectrograms keep the magma colormap and their limits; only text and frame take the book's colors.
    "speecht5_speaker_spectrograms.png": spec(
        "speecht5_speaker_spectrograms", {}, EXP5_WAVS,
        "The spectrograms keep their magma colormap and color limits (-70 to 0 dB); computed from the two "
        "committed WAVs."),
    # Two sentences, both measured; the dotted reference lines stay in the book's ink, so the second
    # sentence takes gray to stay apart from them.
    "mms_speaking_rate.png": spec(
        "mms_speaking_rate",
        {"#1f77b4": "accent", "#ff7f0e": "s2"}, EXP6_DATA,
        "The banking sentence takes the chapter's ink and the dog sentence gray; the dotted lines "
        "(duration at rate 1.0 divided by the rate) stay in the book's ink."),
}


def run(tmp):
    """Run speech_analysis.py as a script on a copy of its inputs under tmp, so every file it writes
    (analysis/results/*, analysis/figures/*) lands in the copy."""
    copy = tmp / "project"
    for d in INPUTS:
        shutil.copytree(PROJECT / d, copy / d)
    argv = sys.argv
    sys.argv = [str(PROJECT / SCRIPT), "--repo", str(copy)]
    try:
        # run_path gives each run a fresh module, so its bootstrap generator starts from the same seed
        runpy.run_path(str(PROJECT / SCRIPT), run_name="__main__")
    finally:
        sys.argv = argv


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
        replay = [{"path": d, "sha256": S.sha256_path(PROJECT / d)} for d in INPUTS]
        for e in entries:
            e["source_sha256"] = script_sha
            # `data` lists what the figure plots; the replay runs the whole analysis, which also reads
            # the other CSVs and WAVs in these two folders
            e["replay_inputs"] = replay
        path = S.write_manifest(HERE, PROJECT.name, CHAPTER, entries, fonts,
                                f"{PROJECT.name}/figures/site/make_site_figures.py")
    finally:
        tempfile.tempdir = None
        shutil.rmtree(work, ignore_errors=True)
    for e in entries:
        o = e["outputs"]
        print(f"{e['name']}: {o['light']['format']} {o['light']['bytes'] // 1024} KB, "
              f"{o['dark']['format']} {o['dark']['bytes'] // 1024} KB; arrays same: "
              f"{e['check']['arrays_same_as_plain_run']} ({e['check']['series']} series); "
              f"plain rerun vs committed: {e['check']['plain_rerun_vs_committed']}")
    print("wrote", path.relative_to(REPO))


if __name__ == "__main__":
    main()
