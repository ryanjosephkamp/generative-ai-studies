"""
Measure the saved images and audio clips and write the results as CSV tables.

The PNG and WAV files are not committed (see .gitignore); a full run of kamp_hw13.py saves them under
hw13_experiments/. Point --experiments-dir at another copy of that folder if needed. The result CSVs
in the repository's hw13_experiments/ are the index of what was generated.

Image measures. Each image is resized to 256 x 256 (Lanczos) and compared with another image:
  - diff: mean absolute difference of the RGB values (0 to 255 scale), averaged over pixels and channels;
  - ssim: structural similarity of the grayscale images (scikit-image defaults, data range 255);
  - hist_overlap: intersection of the two 8 x 8 x 8 RGB color histograms (1 = same color distribution).
These say how much an image changed and how close its colors are, not what it depicts. Pixel and SSIM
values between unaligned images sit near a floor whatever the content.
Per image, laplacian is the mean absolute Laplacian of the full-resolution grayscale image (a
high-frequency measure that rises with fine detail and with leftover noise alike).

Bark measures. Duration and RMS from each WAV, the logged generation time, and generation seconds per
second of audio. The Experiment 7 CSV logs no duration, so the WAV is the only source for those clips.

Outputs (in --out-dir, default hw13_experiments/measures/):
  image_measures.csv    one row per generated image: MD5, Laplacian, and comparison with its reference
  image_comparisons.csv one row per compared pair (sweeps, steps, block settings, seeds, modes)
  scale_sweeps.csv      2A, 2B, and 4A per scale, averaged over seeds
  seed_spread.csv       spread across seeds for the Experiment 7 image settings and the 2A scale-0.0 outputs
  bark_clips.csv        one row per Bark clip
  bark_time_fit.csv     least-squares fits of generation time against clip duration and word count

Usage: python hw13_scripts/hw13_output_measures.py [--experiments-dir DIR] [--out-dir DIR]
"""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage, stats
from scipy.io import wavfile
from skimage.metrics import structural_similarity

from hw13_data_utils import EXPERIMENTS_DIR

SIZE = 256
REFERENCE_FILES = {"items_variation": "cached_inputs/items_variation.png", "mamoeiro": "cached_inputs/mamoeiro.png"}
SWEEP_TOP_SCALE = "1.00"


def md5_of(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


class ImageStore:
    """Loads each image once at 256 x 256 and at full resolution."""

    def __init__(self, root):
        self.root = root
        self.small = {}

    def path(self, rel):
        return self.root / rel

    def load(self, rel):
        if rel not in self.small:
            image = Image.open(self.path(rel)).convert("RGB").resize((SIZE, SIZE), Image.LANCZOS)
            self.small[rel] = np.asarray(image).astype(np.float64)
        return self.small[rel]

    def laplacian(self, rel):
        full = np.asarray(Image.open(self.path(rel)).convert("RGB")).astype(np.float64)
        return float(np.abs(ndimage.laplace(gray(full))).mean())


def gray(rgb):
    return rgb @ np.array([0.299, 0.587, 0.114])


def compare(a, b):
    hist_a = np.histogramdd(a.reshape(-1, 3), bins=8, range=[(0, 256)] * 3)[0]
    hist_b = np.histogramdd(b.reshape(-1, 3), bins=8, range=[(0, 256)] * 3)[0]
    return {
        "diff": round(float(np.abs(a - b).mean()), 2),
        "ssim": round(float(structural_similarity(gray(a), gray(b), data_range=255)), 4),
        "hist_overlap": round(float(np.minimum(hist_a / hist_a.sum(), hist_b / hist_b.sum()).sum()), 4),
    }


def read_image_rows():
    """All generated images with their settings, from the result CSVs."""
    frames = []
    e1 = pd.read_csv(EXPERIMENTS_DIR / "exp1_baselines/exp1_baselines.csv", keep_default_na=False, dtype=str)
    e1 = e1[e1["script"].isin(["GA18B", "GA18C"])]
    frames.append(pd.DataFrame({
        "experiment": "exp1", "sub_experiment": "baseline", "script": e1["script"], "seed": e1["seed"],
        "condition": "default", "reference_image": e1["reference_image"], "file": e1["output_path"]}))
    for name in ["exp2_ga18b_scale", "exp3_ga18c_blocks", "exp4_text_image_interaction"]:
        d = pd.read_csv(EXPERIMENTS_DIR / f"{name}/{name}.csv", keep_default_na=False, dtype=str)
        frames.append(pd.DataFrame({
            "experiment": d["experiment"], "sub_experiment": d["sub_experiment"], "script": d["script"],
            "seed": d["seed"], "condition": [condition_of(r) for _, r in d.iterrows()],
            "reference_image": d["reference_image"], "file": d["image_path"]}))
    e7 = pd.read_csv(EXPERIMENTS_DIR / "exp7_seed_sensitivity/exp7_seed_sensitivity.csv", keep_default_na=False, dtype=str)
    e7 = e7[e7["output_type"] == "image"]
    frames.append(pd.DataFrame({
        "experiment": "exp7", "sub_experiment": "seed", "script": e7["script"], "seed": e7["seed"],
        "condition": "default", "reference_image": [json.loads(p)["reference_image"] for p in e7["parameters_json"]],
        "file": e7["output_path"]}))
    rows = pd.concat(frames, ignore_index=True)
    rows["seed"] = rows["seed"].astype(int)
    return rows


def condition_of(row):
    sub = row["sub_experiment"]
    if sub in ("2a", "2b", "4a", "4b", "4c"):
        text = f"scale={float(row['ip_adapter_scale']):.2f}"
        return text if sub in ("2a", "2b", "4a") else f"{text}; prompt={row['prompt']}"
    if sub == "2c":
        return f"steps={row['num_inference_steps']}"
    if sub == "3a":
        return f"layers={row['target_layers']}"
    if sub == "3b":
        return f"block={row['target_block']}"
    if sub == "3c":
        return f"active_scale={float(row['ip_adapter_scale_active_value']):.2f}"
    if sub in ("3d", "4d"):
        return f"prompt={row['prompt']}"
    if sub == "3e":
        return f"reference={row['reference_image']}"
    if sub == "4e":
        return f"mode={row['conditioning_mode']}"
    return ""


def image_tables(store, rows):
    refs = {name: store.load(rel) for name, rel in REFERENCE_FILES.items()}
    measures = []
    for _, r in rows.iterrows():
        entry = {**r.to_dict(), "md5": md5_of(store.path(r["file"])), "laplacian": round(store.laplacian(r["file"]), 3)}
        if r["reference_image"] in refs:
            entry.update({f"{k}_reference": v for k, v in compare(store.load(r["file"]), refs[r["reference_image"]]).items()})
        measures.append(entry)
    measures = pd.DataFrame(measures)

    def pick(sub, condition, seed):
        hit = rows[(rows["sub_experiment"] == sub) & (rows["condition"] == condition) & (rows["seed"] == seed)]
        return hit["file"].iloc[0] if len(hit) else None

    pairs = []

    def add(comparison, seed, file_a, file_b, label_a, label_b):
        pairs.append({"comparison": comparison, "seed": seed, "condition_a": label_a, "condition_b": label_b,
                      "file_a": file_a, "file_b": file_b, **compare(store.load(file_a), store.load(file_b))})

    # Scale sweeps: against the same seed's top-scale output, the previous scale, and the first scale.
    for sub in ("2a", "2b", "4a"):
        part = rows[rows["sub_experiment"] == sub]
        scales = sorted(part["condition"].unique(), key=lambda c: float(c.split("=")[1]))
        for seed in sorted(part["seed"].unique()):
            for i, cond in enumerate(scales):
                f = pick(sub, cond, seed)
                add(f"{sub} to top scale", seed, f, pick(sub, scales[-1], seed), cond, scales[-1])
                add(f"{sub} to first scale", seed, f, pick(sub, scales[0], seed), cond, scales[0])
                if i:
                    add(f"{sub} to previous scale", seed, f, pick(sub, scales[i - 1], seed), cond, scales[i - 1])
    # Steps against the default 25.
    for seed in (42, 123):
        for steps in (10, 50):
            add("2c to 25 steps", seed, pick("2c", f"steps={steps}", seed), pick("2c", "steps=25", seed), f"steps={steps}", "steps=25")
    # Block-level settings against the 3B "block_2" image. SDXL's third upsampling block has no attention
    # layers, so diffusers drops that entry and sets every adapter layer to 0: that image is the adapter off.
    for seed in (42, 123):
        off = pick("3b", "block=block_2", seed)
        for sub in ("3a", "3b", "3c"):
            part = rows[(rows["sub_experiment"] == sub) & (rows["seed"] == seed)]
            for cond in part["condition"]:
                if cond != "block=block_2":
                    add("3 to adapter off (3B block_2)", seed, pick(sub, cond, seed), off, f"{sub} {cond}", "3b block=block_2")
    for seed in (42, 123, 456):
        for a, b in (("011", "010"), ("111", "110"), ("110", "010"), ("100", "001"), ("010", "100")):
            add("3a layer pairs", seed, pick("3a", f"layers={a}", seed), pick("3a", f"layers={b}", seed), f"layers={a}", f"layers={b}")
        add("4e uniform to block-level", seed, pick("4e", "mode=uniform", seed), pick("4e", "mode=block", seed), "mode=uniform", "mode=block")
    # Seeds: every pair of seeds for each Experiment 7 setting, and the three 2A outputs at scale 0.0.
    for script in ("GA18B", "GA18C"):
        part = rows[(rows["experiment"] == "exp7") & (rows["script"] == script)].sort_values("seed")
        for (sa, fa), (sb, fb) in itertools.combinations(zip(part["seed"], part["file"]), 2):
            add(f"exp7 {script} seed pairs", f"{sa}-{sb}", fa, fb, f"seed={sa}", f"seed={sb}")
    zero = rows[(rows["sub_experiment"] == "2a") & (rows["condition"] == "scale=0.00")].sort_values("seed")
    for (sa, fa), (sb, fb) in itertools.combinations(zip(zero["seed"], zero["file"]), 2):
        add("2a scale 0.00 seed pairs", f"{sa}-{sb}", fa, fb, f"seed={sa}", f"seed={sb}")
    pairs = pd.DataFrame(pairs)

    sweeps = []
    for sub in ("2a", "2b", "4a"):
        m = measures[measures["sub_experiment"] == sub]
        for cond, g in m.groupby("condition", sort=True):
            p = pairs[pairs["condition_a"] == cond]
            row = {"sub_experiment": sub, "scale": float(cond.split("=")[1]), "seeds": len(g),
                   "diff_reference": g["diff_reference"].mean(), "ssim_reference": g["ssim_reference"].mean(),
                   "hist_overlap_reference": g["hist_overlap_reference"].mean()}
            for comparison in ("top scale", "first scale", "previous scale"):
                q = p[p["comparison"] == f"{sub} to {comparison}"]
                key = comparison.replace(" ", "_")
                row[f"diff_{key}"] = q["diff"].mean() if len(q) else np.nan
                row[f"ssim_{key}"] = q["ssim"].mean() if len(q) else np.nan
            sweeps.append(row)
    sweeps = pd.DataFrame(sweeps).round(4)

    spread = []
    groups = [("exp7 GA18B (scale 0.8, empty prompt, ItemsVariation)", measures[(measures["experiment"] == "exp7") & (measures["script"] == "GA18B")], "exp7 GA18B seed pairs"),
              ("exp7 GA18C (block-level, cat prompt, Mamoeiro)", measures[(measures["experiment"] == "exp7") & (measures["script"] == "GA18C")], "exp7 GA18C seed pairs"),
              ("2a scale 0.00 (adapter off, empty prompt)", measures[(measures["sub_experiment"] == "2a") & (measures["condition"] == "scale=0.00")], "2a scale 0.00 seed pairs")]
    for label, g, comparison in groups:
        stack = np.stack([store.load(f) for f in g["file"]])
        sd = stack.std(axis=0, ddof=1)
        p = pairs[pairs["comparison"] == comparison]
        spread.append({"setting": label, "seeds": len(g), "rms_sd": float(np.sqrt((sd ** 2).mean())),
                       "mean_pixel_sd": float(sd.mean()), "mean_pairwise_diff": p["diff"].mean(),
                       "mean_pairwise_ssim": p["ssim"].mean(), "min_pairwise_ssim": p["ssim"].min(),
                       "max_pairwise_ssim": p["ssim"].max()})
    spread = pd.DataFrame(spread).round(4)
    return measures, pairs, sweeps, spread


def bark_tables(root):
    e1 = pd.read_csv(EXPERIMENTS_DIR / "exp1_baselines/exp1_baselines.csv", keep_default_na=False, dtype=str)
    e1 = e1[e1["script"] == "GA19C"]
    e6 = pd.read_csv(EXPERIMENTS_DIR / "exp6_ga19c_tts/exp6_ga19c_tts.csv", keep_default_na=False, dtype=str)
    e7 = pd.read_csv(EXPERIMENTS_DIR / "exp7_seed_sensitivity/exp7_seed_sensitivity.csv", keep_default_na=False, dtype=str)
    e7 = e7[e7["script"] == "GA19C"]
    rows = []
    for _, r in e1.iterrows():
        rows.append(("exp1", "baseline", "default", r["seed"], r["input_text"], r["output_path"], np.nan, r["generation_time_sec"], r["timestamp"]))
    for _, r in e6.iterrows():
        rows.append(("exp6", r["sub_experiment"], r["text_category"], r["seed"], r["input_text"], f"exp6_ga19c_tts/{r['output_path']}",
                     float(r["audio_duration_sec"]), r["generation_time_sec"], r["timestamp"]))
    for _, r in e7.iterrows():
        rows.append(("exp7", "seed", "seed", r["seed"], r["prompt"], r["output_path"], np.nan, r["generation_time_sec"], r["timestamp"]))
    clips = []
    for exp, sub, category, seed, text, rel, logged_duration, gen_time, stamp in rows:
        path = root / rel
        rate, audio = wavfile.read(path)
        audio = audio.astype(np.float64)
        duration = len(audio) / rate
        clips.append({"experiment": exp, "sub_experiment": sub, "text_category": category, "seed": int(seed),
                      "words": len(str(text).split()), "file": rel, "sample_rate": rate,
                      "duration_sec": round(duration, 4), "logged_duration_sec": logged_duration,
                      "rms": round(float(np.sqrt((audio ** 2).mean())), 6), "md5": md5_of(path),
                      "generation_time_sec": float(gen_time), "seconds_per_audio_second": round(float(gen_time) / duration, 3),
                      "timestamp": stamp})
    clips = pd.DataFrame(clips).sort_values("timestamp", kind="stable").reset_index(drop=True)
    clips["first_call"] = clips.index == 0

    fits = []
    for label, sub in (("calls after the first", clips[~clips["first_call"]]), ("all calls", clips)):
        for x in ("duration_sec", "words"):
            fit = stats.linregress(sub[x], sub["generation_time_sec"])
            fits.append({"calls": label, "n": len(sub), "predictor": x, "intercept_sec": round(fit.intercept, 3),
                         "slope": round(fit.slope, 4), "r_squared": round(fit.rvalue ** 2, 4)})
    seeds = clips[clips["experiment"] == "exp7"]
    fit = stats.linregress(seeds["duration_sec"], seeds["generation_time_sec"])
    fits.append({"calls": "Experiment 7 seeds", "n": len(seeds), "predictor": "duration_sec", "intercept_sec": round(fit.intercept, 3),
                 "slope": round(fit.slope, 4), "r_squared": round(fit.rvalue ** 2, 4)})
    return clips, pd.DataFrame(fits)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--experiments-dir", type=Path, default=EXPERIMENTS_DIR,
                        help="folder holding the saved PNGs, WAVs, and cached_inputs/ (default: hw13_experiments)")
    parser.add_argument("--out-dir", type=Path, default=EXPERIMENTS_DIR / "measures")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    store = ImageStore(args.experiments_dir)
    rows = read_image_rows()
    missing = [f for f in rows["file"] if not (args.experiments_dir / f).exists()]
    if missing:
        raise SystemExit(
            f"{len(missing)} of {len(rows)} saved images are missing under {args.experiments_dir} "
            f"(first: {missing[0]}). Run kamp_hw13.py first, or pass --experiments-dir."
        )
    measures, pairs, sweeps, spread = image_tables(store, rows)
    clips, fits = bark_tables(args.experiments_dir)

    outputs = {"image_measures.csv": measures, "image_comparisons.csv": pairs, "scale_sweeps.csv": sweeps,
               "seed_spread.csv": spread, "bark_clips.csv": clips, "bark_time_fit.csv": fits}
    for name, table in outputs.items():
        table.to_csv(args.out_dir / name, index=False)
    print(f"Images: {len(measures)} ({measures['md5'].nunique()} distinct); pairs compared: {len(pairs)}")
    print(f"Bark clips: {len(clips)} ({clips['md5'].nunique()} distinct)")
    print(spread.to_string(index=False))
    print(fits.to_string(index=False))
    print(f"Saved {', '.join(outputs)} in {args.out_dir}")


if __name__ == "__main__":
    main()
