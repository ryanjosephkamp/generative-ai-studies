"""Score the convergence study's images: CLIP score, similarity across steps, and spacing.

Reads the job's results folder (units/*.json, images/, latents/) and, optionally, the February
grid's image folders (images/individual/steps_XXX_guidance_YYY.Y/) and its metrics.csv. Writes
CSV tables, the pre-stated predictions with their measured values (predictions.json), and figures.

Two CLIP judges, both ViT-L/14 at pinned revisions, loaded from the local Hugging Face cache only:
"clip" is OpenAI's, whose text encoder is the one that conditions Stable Diffusion 1.5, and
"laion" is LAION-2B's, trained independently of the generator. Every score and cosine is
reported for both; predictions 5 and 6 are decided by the independent judge. The similarity
measures need no other model: CLIP image-embedding cosine, SSIM on grayscale, mean absolute
pixel difference, and the relative change of the final latents.

Paired comparisons (trailing minus leading, image minus noise) are over 4 prompts crossed with
3 seeds, so next to the bootstrap interval each reports how many of the pairs are positive and
the median per prompt.

For the February grid, the report's statistics (summary, correlations, CVs, guidance means) are
computed twice: over all 961 runs and over steps 3 to 30 only, since the 0-step runs decode the
starting noise and the 1- and 2-step runs start at timesteps 1 and 501 and stay noise.

The written tables hold no machine paths: image and latent paths are relative to the results
folder, each grid image's path is relative to its grid folder, and each grid folder is named by
its label (--grid-labels, or the run folder's name). The image-embedding caches go to --cache-dir
(default: --out).

Usage:
    python convergence_analysis.py --results RESULTS --out ANALYSIS \
        [--grid ORIGINAL/images/individual FILLS/images/individual] [--grid-labels NAME NAME] \
        [--grid-metrics ORIGINAL/data/metrics.csv] [--cache-dir CACHE] [--device cpu|mps]
    python convergence_analysis.py --smoke --out /tmp/analysis-smoke
"""

import argparse
import gc
import glob
import hashlib
import itertools
import json
import os
import sys
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from PIL import Image

JUDGES = {
    "clip": ("openai/clip-vit-large-patch14", "32bd64288804d66eefd0ccbe215aa642df71cc41",
             "OpenAI CLIP ViT-L/14 (the text encoder that conditions SD 1.5)"),
    "laion": ("laion/CLIP-ViT-L-14-laion2B-s32B-b82K", "1627032197142fbe2a7cfec626f4ced3ae60d07a",
              "LAION-2B CLIP ViT-L/14 (independent of the generator)"),
}
# Which judge decides each prediction; the other judge's values are reported beside it.
DECIDING_JUDGE = {1: "clip", 2: "clip", 3: "clip", 4: "clip", 5: "laion", 6: "laion", 7: "clip"}
GRID_PROMPT = "Acrylic palette knife painting of a flower"
CONTENT_THRESHOLD = 0.95   # CLIP-image cosine to the 50-step image
PIXEL_THRESHOLD = 0.90     # SSIM to the 50-step image
REFERENCE_ARM, REFERENCE_STEPS = "pndm-leading", 50
SHARED_GUIDANCE = [0.0, 1.0, 2.0, 4.0, 12.0, 20.0, 30.0]
FIRST_DENOISED_STEP = 3    # grid rows below this are undenoised noise
BOOTSTRAP = 10_000
GRID_METRICS = ["mean_pixel", "std_pixel", "saturation_pct", "dynamic_range", "colorfulness",
                "entropy", "generation_time_sec"]

# Light chart surface and ink, categorical slots, and a blue ramp for ordered values.
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
BLUE_RAMP = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#184f95", "#0d366b"]
SEQUENTIAL = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


# ---------------------------------------------------------------- loading

def load_units(results):
    rows = []
    for path in sorted(glob.glob(os.path.join(results, "units", "*.json"))):
        with open(path) as f:
            rec = json.load(f)
        row = {k: rec[k] for k in ("id", "arm", "scheduler", "spacing", "prompt_index", "prompt",
                                   "seed", "guidance", "steps", "unet_passes")}
        row["image"] = os.path.join(results, "images", rec["id"] + ".png")
        row["latent"] = os.path.join(results, "latents", rec["id"] + ".npy")
        row.update({f"px_{k}": v for k, v in rec["metrics"].items()
                    if k not in ("num_inference_steps", "guidance_scale")})
        rows.append(row)
    if not rows:
        raise SystemExit(f"No unit records in {results}/units")
    df = pd.DataFrame(rows)
    df["prompt_index"] = df["prompt_index"].astype("Int64")
    return df


def grid_label(folder):
    """A short name for a grid image folder: its run folder's name (the parent of images/individual)."""
    parts = [p for p in os.path.normpath(folder).split(os.sep) if p]
    while parts and parts[-1] in ("individual", "images"):
        parts.pop()
    return parts[-1] if parts else folder


def load_grid(dirs, labels=None):
    """One clean final image per setting; earlier folders win (originals before reruns).

    `source` is each folder's label (from `labels`, else `grid_label`), so the written tables
    name the folder without the machine's paths."""
    labels = list(labels) if labels else [grid_label(d) for d in dirs]
    if len(labels) != len(dirs):
        raise SystemExit(f"{len(labels)} grid labels for {len(dirs)} grid folders")
    seen = {}
    for d, label in zip(dirs, labels):
        for folder in sorted(glob.glob(os.path.join(d, "steps_*_guidance_*"))):
            name = os.path.basename(folder)
            if name in seen or name.endswith(".partial"):
                continue
            for f in ("final_hq.png", "step_last.png"):
                if os.path.exists(os.path.join(folder, f)):
                    seen[name] = {"setting": name, "steps": int(name[6:9]),
                                  "guidance": float(name.split("_guidance_")[1]),
                                  "image": os.path.join(folder, f), "source": label,
                                  "folder": d}
                    break
    return pd.DataFrame(list(seen.values()))


def relative_paths(table, columns, root):
    """A copy of `table` whose path columns are relative to `root` (or to each row's `folder`)."""
    out = table.copy()
    for col in columns:
        if col not in out:
            continue
        if root is None and "folder" in out:
            out[col] = [os.path.relpath(p, f) if isinstance(p, str) else p
                        for p, f in zip(out[col], out["folder"])]
        else:
            out[col] = [os.path.relpath(p, root) if isinstance(p, str) else p for p in out[col]]
    return out.drop(columns=["folder"], errors="ignore")


# ---------------------------------------------------------------- measures

class Judge:
    """A CLIP model's unit-length embeddings, with an on-disk cache of image embeddings."""

    def __init__(self, name, device, cache_dir):
        from transformers import CLIPModel, CLIPProcessor

        model_id, revision, _ = JUDGES[name]
        self.name, self.device = name, device
        self.model = CLIPModel.from_pretrained(model_id, revision=revision,
                                               local_files_only=True).eval().to(device)
        self.processor = CLIPProcessor.from_pretrained(model_id, revision=revision,
                                                       local_files_only=True, use_fast=False)
        self.cache_path = os.path.join(cache_dir, f"{name}_image_embeddings.npz")
        self.cache = {}
        if os.path.exists(self.cache_path):
            with np.load(self.cache_path) as z:
                self.cache = {k: z[k] for k in z.files}

    @staticmethod
    @lru_cache(maxsize=None)
    def _key(path):
        """SHA-256 of the file's bytes, so a copied or rewritten identical image reuses its embedding."""
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()

    def _save(self):
        tmp = self.cache_path + ".partial.npz"
        np.savez(tmp, **self.cache)
        os.replace(tmp, self.cache_path)

    @torch.inference_mode()
    def text(self, prompts):
        tok = self.processor(text=list(prompts), padding=True, return_tensors="pt").to(self.device)
        emb = self.model.text_projection(self.model.text_model(**tok).pooler_output)
        return torch.nn.functional.normalize(emb, dim=-1).float().cpu().numpy()

    @torch.inference_mode()
    def images(self, paths, batch=8, log_every=200):
        paths = list(paths)
        todo = [p for p in dict.fromkeys(paths) if self._key(p) not in self.cache]
        for i in range(0, len(todo), batch):
            chunk = todo[i:i + batch]
            ims = []
            for p in chunk:
                with Image.open(p) as im:
                    ims.append(im.convert("RGB"))
            px = self.processor(images=ims, return_tensors="pt")["pixel_values"].to(self.device)
            emb = self.model.visual_projection(self.model.vision_model(pixel_values=px).pooler_output)
            emb = torch.nn.functional.normalize(emb, dim=-1).float().cpu().numpy()
            for p, e in zip(chunk, emb):
                self.cache[self._key(p)] = e
            done = i + len(chunk)
            if done % log_every < batch or done == len(todo):
                self._save()
                print(f"  {self.name} images: {done} of {len(todo)} new", flush=True)
        if not paths:
            return np.zeros((0, 768), dtype=np.float32)
        return np.stack([self.cache[self._key(p)] for p in paths])


@lru_cache(maxsize=64)
def rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


@lru_cache(maxsize=64)
def gray(path):
    a = rgb(path).astype(np.float64) / 255.0
    return a @ np.array([0.299, 0.587, 0.114])


def ssim(path_a, path_b):
    from skimage.metrics import structural_similarity

    a, b = gray(path_a), gray(path_b)
    if a.shape != b.shape:
        return np.nan
    return float(structural_similarity(a, b, data_range=1.0))


def mean_abs_diff(path_a, path_b):
    a, b = rgb(path_a), rgb(path_b)
    if a.shape != b.shape:
        return np.nan
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


def latent_change(path_a, path_b):
    a = np.load(path_a).astype(np.float32)
    b = np.load(path_b).astype(np.float32)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


def measures(path_a, path_b, vec_a, vec_b, latent_a=None, latent_b=None):
    """Similarity of two images: each judge's cosine (vec_* map judge -> embedding), SSIM, MAD."""
    out = {f"{name}_cos": float(vec_a[name] @ vec_b[name]) for name in vec_a}
    out["ssim"] = ssim(path_a, path_b)
    out["mad"] = mean_abs_diff(path_a, path_b)
    if latent_a and latent_b and os.path.exists(latent_a) and os.path.exists(latent_b):
        out["latent_change"] = latent_change(latent_a, latent_b)
    return out


def compare(df, i, j, emb):
    """Similarity measures between rows i and j of df (emb: judge -> row-aligned embeddings)."""
    a, b = df.loc[i], df.loc[j]
    return measures(a["image"], b["image"], {n: e[i] for n, e in emb.items()},
                    {n: e[j] for n, e in emb.items()}, a.get("latent"), b.get("latent"))


def bootstrap_median(values, seed=0):
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    meds = np.median(v[rng.integers(0, len(v), size=(BOOTSTRAP, len(v)))], axis=1)
    return float(np.median(v)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def paired_stats(values, prompts):
    """Median with a bootstrap interval, how many pairs are positive, and the median per prompt.

    The pairs are prompts crossed with seeds, not independent draws, so the count and the
    per-prompt medians belong next to the interval.
    """
    v = np.asarray(values, dtype=float)
    p = np.asarray(prompts)
    keep = ~np.isnan(v)
    v, p = v[keep], p[keep]
    med, lo, hi = bootstrap_median(v)
    return {"median": med, "ci95": [lo, hi], "k_positive": int((v > 0).sum()), "n": int(len(v)),
            "per_prompt_median": {str(int(k)): float(np.median(v[p == k])) for k in sorted(set(p))}}


# ---------------------------------------------------------------- tables

def score_units(df, emb, texts, order):
    """Per judge: the score against each prompt, the own-prompt score, margin, and noise baseline."""
    for name in emb:
        sims = 100.0 * emb[name] @ texts[name].T
        for col, p in enumerate(order):
            df[f"{name}_p{p}"] = sims[:, col]
        own, others = [], []
        for i, row in df.iterrows():
            if pd.isna(row["prompt_index"]):
                own.append(np.nan)
                others.append(np.nan)
                continue
            p = int(row["prompt_index"])
            own.append(df.at[i, f"{name}_p{p}"])
            rest = [df.at[i, f"{name}_p{q}"] for q in order if q != p]
            others.append(np.mean(rest) if rest else np.nan)
        df[f"{name}_score"] = own
        df[f"{name}_margin"] = np.array(own, dtype=float) - np.array(others, dtype=float)
        noise = df[df["arm"] == "noise"].set_index("seed")
        df[f"{name}_noise_baseline"] = [
            noise.at[s, f"{name}_p{int(p)}"] if pd.notna(p) and s in noise.index else np.nan
            for s, p in zip(df["seed"], df["prompt_index"])]
    return df


def step_pairs(df, emb):
    """Consecutive grid steps; `gap` is the step difference, which is not constant on this grid."""
    rows = []
    gen = df[df["arm"] != "noise"]
    for key, g in gen.groupby(["arm", "prompt_index", "seed", "guidance"]):
        idx = list(g.sort_values("steps").index)
        for i, j in zip(idx[:-1], idx[1:]):
            rows.append({"arm": key[0], "prompt_index": key[1], "seed": key[2], "guidance": key[3],
                         "steps_from": int(df.at[i, "steps"]), "steps_to": int(df.at[j, "steps"]),
                         "gap": int(df.at[j, "steps"] - df.at[i, "steps"]), **compare(df, i, j, emb)})
    return pd.DataFrame(rows)


def to_reference(df, emb):
    rows = []
    ref = df[(df["arm"] == REFERENCE_ARM) & (df["steps"] == REFERENCE_STEPS)]
    ref_index = {(r.prompt_index, r.seed, r.guidance): i for i, r in ref.iterrows()}
    for i, r in df[df["arm"] != "noise"].iterrows():
        j = ref_index.get((r.prompt_index, r.seed, r.guidance))
        if j is None or j == i:
            continue
        rows.append({"arm": r.arm, "prompt_index": r.prompt_index, "seed": r.seed,
                     "guidance": r.guidance, "steps": int(r.steps), **compare(df, i, j, emb)})
    return pd.DataFrame(rows)


def spacing_pairs(df, emb):
    rows = []
    gen = df[df["arm"] != "noise"]
    for sched in ("pndm", "ddim"):
        lead = gen[(gen["scheduler"] == sched) & (gen["spacing"] == "leading")]
        trail = gen[(gen["scheduler"] == sched) & (gen["spacing"] == "trailing")]
        lead_index = {(r.prompt_index, r.seed, r.guidance, r.steps): i for i, r in lead.iterrows()}
        for j, r in trail.iterrows():
            i = lead_index.get((r.prompt_index, r.seed, r.guidance, r.steps))
            if i is None:
                continue
            row = {"scheduler": sched, "prompt_index": r.prompt_index, "seed": r.seed,
                   "guidance": r.guidance, "steps": int(r.steps)}
            for name in emb:
                row[f"{name}_leading"] = df.at[i, f"{name}_score"]
                row[f"{name}_trailing"] = df.at[j, f"{name}_score"]
                row[f"{name}_difference"] = df.at[j, f"{name}_score"] - df.at[i, f"{name}_score"]
            row.update(compare(df, i, j, emb))
            rows.append(row)
    return pd.DataFrame(rows)


def spacing_summary(spacing, judges):
    rows = []
    if not len(spacing):
        return pd.DataFrame()
    for (sched, g, n), s in spacing.groupby(["scheduler", "guidance", "steps"]):
        row = {"scheduler": sched, "guidance": g, "steps": n}
        for name in judges:
            st = paired_stats(s[f"{name}_difference"], s["prompt_index"])
            row.update({f"{name}_median_difference": st["median"], f"{name}_ci_low": st["ci95"][0],
                        f"{name}_ci_high": st["ci95"][1], f"{name}_k_positive": st["k_positive"],
                        f"{name}_n": st["n"]})
            row.update({f"{name}_median_prompt{p}": v for p, v in st["per_prompt_median"].items()})
        rows.append(row)
    return pd.DataFrame(rows)


def settled_step(steps, values, threshold):
    """Smallest step from which every value, its own included, is >= threshold.

    The caller passes the steps below 50. None ("never") if the last value is below the threshold.
    """
    order = np.argsort(steps)
    steps, values = np.asarray(steps)[order], np.asarray(values)[order]
    settled = None
    for k in range(len(steps) - 1, -1, -1):
        if values[k] >= threshold:
            settled = int(steps[k])
        else:
            break
    return settled


def convergence(ref, judges):
    """N_c per judge (CLIP cosine to 50 steps) and N_p (SSIM); "never" counts as 50 in the *_or_50 columns."""
    rows = []
    a = ref[ref["arm"] == REFERENCE_ARM]
    for key, g in a.groupby(["prompt_index", "seed", "guidance"]):
        row = {"prompt_index": key[0], "seed": key[1], "guidance": key[2]}
        for name in judges:
            n_c = settled_step(g["steps"], g[f"{name}_cos"], CONTENT_THRESHOLD)
            row[f"content_settled_step_{name}"] = np.nan if n_c is None else n_c
        n_p = settled_step(g["steps"], g["ssim"], PIXEL_THRESHOLD)
        row["pixels_settled_step"] = np.nan if n_p is None else n_p
        rows.append(row)
    out = pd.DataFrame(rows)
    for col in [c for c in out.columns if "settled_step" in c]:
        out[col + "_or_50"] = out[col].fillna(REFERENCE_STEPS)
    return out


def guidance_saturation(df, judges):
    rows = []
    a = df[(df["arm"] == REFERENCE_ARM) & (df["steps"] == REFERENCE_STEPS)]
    for key, g in a.groupby(["prompt_index", "seed"]):
        row = {"prompt_index": key[0], "seed": key[1]}
        for name in judges:
            best = g[f"{name}_score"].max()
            row[f"g_sat_{name}"] = g[g[f"{name}_score"] >= best - 1.0]["guidance"].min()
            row[f"best_{name}"] = best
        rows.append(row)
    return pd.DataFrame(rows)


def calibration(df, emb):
    """At 50 steps (PNDM-leading): similarity between different seeds of the same prompt, and
    between different prompts with the same seed, at each guidance. These place the 0.95 cosine
    and 0.90 SSIM thresholds of N_c and N_p on a common footing."""
    a = df[(df["arm"] == REFERENCE_ARM) & (df["steps"] == REFERENCE_STEPS)]
    rows = []
    for g, gg in a.groupby("guidance"):
        for p, pp in gg.groupby("prompt_index"):
            for i, j in itertools.combinations(list(pp.sort_values("seed").index), 2):
                rows.append({"guidance": g, "kind": "same prompt, other seed", "prompt_a": p, "prompt_b": p,
                             "seed_a": df.at[i, "seed"], "seed_b": df.at[j, "seed"], **compare(df, i, j, emb)})
        for s, ss in gg.groupby("seed"):
            for i, j in itertools.combinations(list(ss.sort_values("prompt_index").index), 2):
                rows.append({"guidance": g, "kind": "other prompt, same seed", "prompt_a": df.at[i, "prompt_index"],
                             "prompt_b": df.at[j, "prompt_index"], "seed_a": s, "seed_b": s,
                             **compare(df, i, j, emb)})
    return pd.DataFrame(rows)


def calibration_summary(calib, judges, guidance=None):
    if not len(calib):
        return {}
    c = calib if guidance is None else calib[calib.guidance == guidance]
    out = {}
    for kind, k in c.groupby("kind"):
        out[kind] = {"n": int(len(k))}
        for col in [f"{n}_cos" for n in judges] + ["ssim"]:
            out[kind][col] = {"median": float(k[col].median()), "min": float(k[col].min()),
                              "max": float(k[col].max())}
    return out


def threshold_position(threshold, baseline):
    """Where a threshold sits between the other-seed level (0) and identical images (1)."""
    if baseline is None or np.isnan(baseline) or baseline >= 1:
        return np.nan
    return float((threshold - baseline) / (1.0 - baseline))


# ---------------------------------------------------------------- predictions

def predictions_for(judge, df, spacing, conv, sat, calib, grid_cmp, judges):
    """The seven checks, with scores and cosines from one judge (SSIM and MAD are judge-free)."""
    S, COS = f"{judge}_score", f"{judge}_cos"
    NC = f"content_settled_step_{judge}_or_50"

    def med(x):
        x = pd.Series(x, dtype=float).dropna()
        return float(x.median()) if len(x) else np.nan

    A = df[df["arm"] == REFERENCE_ARM]
    out = {}

    def add(pid, statement, measured, held):
        held = None if held is None or (isinstance(held, float) and np.isnan(held)) else bool(held)
        out[pid] = {"prediction": statement, "measured": measured, "held": held}

    m1, gaps = {}, {}
    for n in (1, 2, 3):
        a = A[(A.guidance == 7.5) & (A.steps == n)]
        gap = a[S] - a[f"{judge}_noise_baseline"]
        st = paired_stats(gap, a["prompt_index"]) if len(a) else None
        gaps[n] = st["median"] if st else np.nan
        if st:
            st["k_within_3"] = int((gap.abs() <= 3).sum())
            st["k_at_least_5"] = int((gap >= 5).sum())
            m1[f"gap_n{n}"] = st
    add(1, "PNDM-leading at 7.5: N=1 and 2 within 3 points of the noise baseline; N=3 at least 5 above",
        m1, None if any(np.isnan(v) for v in gaps.values())
        else abs(gaps[1]) <= 3 and abs(gaps[2]) <= 3 and gaps[3] >= 5)

    m2, held2 = {}, []
    for sched in ("pndm", "ddim"):
        s = spacing[(spacing.scheduler == sched) & (spacing.guidance == 7.5)] if len(spacing) else spacing
        if len(s) == 0 or (s.steps == 2).sum() == 0:
            continue
        s2 = s[s.steps == 2]
        st = paired_stats(s2[f"{judge}_difference"], s2["prompt_index"])
        tr = df[(df.arm == f"{sched}-trailing") & (df.guidance == 7.5) & (df.steps == 1)]
        st1 = paired_stats(tr[S] - tr[f"{judge}_noise_baseline"], tr["prompt_index"])
        m2[sched] = {"n2_trailing_minus_leading": st, "n1_trailing_minus_noise": st1}
        held2.append(st["median"] >= 5 and st["ci95"][0] > 0 and st1["median"] >= 3)
    add(2, "At 7.5, N=2: trailing beats leading by >= 5 (CI above 0), PNDM and DDIM; N=1 trailing >= 3 above noise",
        m2, all(held2) if len(held2) == 2 else None)

    m3, held3 = {}, []
    for sched in ("pndm", "ddim"):
        s = spacing[(spacing.scheduler == sched) & (spacing.guidance == 7.5) & (spacing.steps == 10)] \
            if len(spacing) else spacing
        if len(s) == 0:
            continue
        st = paired_stats(s[f"{judge}_difference"], s["prompt_index"])
        st["k_within_1"] = int((s[f"{judge}_difference"].abs() < 1).sum())
        m3[sched] = {"trailing_minus_leading": st, "median_cos": med(s[COS])}
        held3.append(abs(st["median"]) < 1 and m3[sched]["median_cos"] >= 0.90)
    add(3, "At 7.5, N=10: |median trailing-leading| < 1 and median cosine >= 0.90", m3,
        all(held3) if len(held3) == 2 else None)

    c75 = conv[conv.guidance == 7.5] if len(conv) else conv
    nc = med(c75[NC]) if len(c75) else np.nan
    npx = med(c75["pixels_settled_step_or_50"]) if len(c75) else np.nan
    cal = calibration_summary(calib, judges, 7.5)
    other_seed = cal.get("same prompt, other seed", {})
    m4 = {"median_N_c": nc, "median_N_p": npx, "never_counts_as": REFERENCE_STEPS,
          "calibration_at_7.5_50_steps": cal,
          "threshold_position": {
              "cos": threshold_position(CONTENT_THRESHOLD, other_seed.get(COS, {}).get("median", np.nan)),
              "ssim": threshold_position(PIXEL_THRESHOLD, other_seed.get("ssim", {}).get("median", np.nan))},
          "note": ("0 = the median similarity of two seeds of the same prompt at 50 steps, 1 = identical "
                   "images; below 0, an image of another seed would already pass the threshold. The "
                   "thresholds sit at different points of their own scales, so the order of N_c and "
                   "N_p is not a finding by itself.")}
    add(4, "PNDM-leading at 7.5: median N_c <= 15 and median N_p >= 25", m4,
        None if np.isnan(nc) or np.isnan(npx) else nc <= 15 and npx >= 25)

    if len(conv):
        low = med(conv[conv.guidance.isin([4.0, 7.5])][NC])
        high = med(conv[conv.guidance.isin([20.0, 30.0])][NC])
    else:
        low = high = np.nan
    add(5, "Median N_c at guidance 20 and 30 at least 5 steps later than at 4 and 7.5",
        {"median_N_c_g4_7.5": low, "median_N_c_g20_30": high, "never_counts_as": REFERENCE_STEPS},
        None if np.isnan(low) or np.isnan(high) else high - low >= 5)

    a50 = A[A.steps == REFERENCE_STEPS]
    s12, s30 = med(a50[a50.guidance == 12.0][S]), med(a50[a50.guidance == 30.0][S])
    gsat = med(sat[f"g_sat_{judge}"]) if len(sat) else np.nan
    add(6, "At 50 steps: median G_sat in [4, 12]; median score at 30 no more than 1 above 12",
        {"median_G_sat": gsat, "median_score_g12": s12, "median_score_g30": s30},
        None if any(np.isnan([gsat, s12, s30])) else 4 <= gsat <= 12 and s30 - s12 <= 1)

    if grid_cmp is not None and len(grid_cmp):
        m7 = {"shared_settings": int(len(grid_cmp)), "pixel_identical": int(grid_cmp["identical"].sum()),
              "median_cos": med(grid_cmp[COS]), "median_mad": med(grid_cmp["mad"]),
              "by_grid_folder": {src: {"settings": int(len(g)), "pixel_identical": int(g["identical"].sum()),
                                       "median_cos": med(g[COS]), "median_mad": med(g["mad"])}
                                 for src, g in grid_cmp.groupby("grid_source")}}
        held7 = m7["pixel_identical"] == 0 and m7["median_cos"] >= 0.99 and m7["median_mad"] <= 3
    else:
        m7, held7 = {"shared_settings": 0}, None
    add(7, "Original prompt, seed 42, shared settings: none identical; median cosine >= 0.99; median MAD <= 3",
        m7, held7)
    return out


def check_predictions(df, spacing, conv, sat, calib, grid_cmp, judges):
    per_judge = {j: predictions_for(j, df, spacing, conv, sat, calib, grid_cmp, judges) for j in judges}
    out = []
    for pid in range(1, 8):
        decide = DECIDING_JUDGE[pid] if DECIDING_JUDGE[pid] in per_judge else judges[0]
        entry = {"id": pid, "judge": JUDGES[decide][2], **per_judge[decide][pid]}
        entry["other_judges"] = {JUDGES[j][2]: {"measured": per_judge[j][pid]["measured"],
                                                "held": per_judge[j][pid]["held"]}
                                 for j in judges if j != decide}
        out.append(entry)
    return out


# ---------------------------------------------------------------- the February grid

def grid_tables(grid, gemb, emb, texts, order, df):
    """Grid scores per judge, unit-step similarity, and prediction 7's run-vs-grid comparison."""
    for name, e in gemb.items():
        if 0 in order:
            p0 = order.index(0)
            grid[f"{name}_score"] = 100.0 * e @ texts[name][p0]
            others = [k for k, p in enumerate(order) if p != 0]
            grid[f"{name}_margin"] = (grid[f"{name}_score"] - (100.0 * e @ texts[name][others].T).mean(axis=1)
                                      if others else np.nan)
        else:
            grid[f"{name}_score"] = np.nan
    pairs = []
    for g, col in grid.groupby("guidance"):
        idx = list(col.sort_values("steps").index)
        for i, j in zip(idx[:-1], idx[1:]):
            if grid.at[j, "steps"] - grid.at[i, "steps"] != 1:
                continue
            pairs.append({"guidance": g, "steps_from": int(grid.at[i, "steps"]),
                          "steps_to": int(grid.at[j, "steps"]), **compare(grid, i, j, gemb)})
    a = df[(df.arm == REFERENCE_ARM) & (df.prompt_index == 0) & (df.seed == 42)]
    by_setting = {(int(r.steps), float(r.guidance)): i for i, r in grid.iterrows()}
    rows = []
    for i, r in a.iterrows():
        if r.guidance not in SHARED_GUIDANCE or (int(r.steps), float(r.guidance)) not in by_setting:
            continue
        j = by_setting[(int(r.steps), float(r.guidance))]
        x, y = rgb(r.image), rgb(grid.at[j, "image"])
        rows.append({"steps": int(r.steps), "guidance": r.guidance, "grid_source": grid.at[j, "source"],
                     "identical": bool(x.shape == y.shape and (x == y).all()),
                     **measures(r.image, grid.at[j, "image"], {n: e[i] for n, e in emb.items()},
                                {n: e[j] for n, e in gemb.items()})})
    return grid, pd.DataFrame(pairs), pd.DataFrame(rows)


def grid_report(metrics_csv, grid=None):
    """The report's statistics over all runs and over steps 3 to 30 (the denoised runs)."""
    m = pd.read_csv(metrics_csv)
    metrics = list(GRID_METRICS)
    if grid is not None and len(grid):
        cols = [c for c in grid.columns if c.endswith("_score")]
        if cols:
            g = grid[["steps", "guidance", *cols]].rename(
                columns={"steps": "num_inference_steps", "guidance": "guidance_scale"})
            m = m.merge(g, on=["num_inference_steps", "guidance_scale"], how="left")
            metrics += cols
    subsets = {"all steps (0 to 30)": m,
               f"steps {FIRST_DENOISED_STEP} to 30": m[m.num_inference_steps >= FIRST_DENOISED_STEP]}
    S, G = "num_inference_steps", "guidance_scale"
    summary, corr, sens, by_g = [], [], [], []
    for label, d in subsets.items():
        for k in metrics:
            x = d[k].dropna()
            summary.append({"rows": label, "metric": k, "n": int(len(x)), "mean": x.mean(),
                            "std": x.std(), "min": x.min(), "max": x.max(), "median": x.median(),
                            "cv_pct": 100 * x.std() / x.mean() if x.mean() else np.nan})
        c = d[[S, G, *metrics]].corr()
        for a, b in itertools.combinations([S, G, *metrics], 2):
            corr.append({"rows": label, "a": a, "b": b, "r": c.loc[a, b]})
        bs, bg = d.groupby(S)[metrics].mean(), d.groupby(G)[metrics].mean()
        for k in metrics:
            cs = 100 * bs[k].std() / bs[k].mean() if bs[k].mean() else np.nan
            cg = 100 * bg[k].std() / bg[k].mean() if bg[k].mean() else np.nan
            sens.append({"rows": label, "metric": k, "cv_of_step_means_pct": cs,
                         "cv_of_guidance_means_pct": cg,
                         "larger": "steps" if cs > cg else "guidance", "ratio": max(cs, cg) / min(cs, cg)
                         if min(cs, cg) else np.nan})
        for gval, row in bg.iterrows():
            by_g.append({"rows": label, "guidance": gval, **row.to_dict()})
    summary, corr, sens, by_g = map(pd.DataFrame, (summary, corr, sens, by_g))
    wide = corr.pivot_table(index=["a", "b"], columns="rows", values="r").reset_index()
    labels = list(subsets)
    wide["change"] = wide[labels[1]] - wide[labels[0]]
    # A sign change counts only when both correlations are at least 0.05 in size.
    wide["sign_flips"] = ((np.sign(wide[labels[1]]) != np.sign(wide[labels[0]]))
                          & (wide[labels[0]].abs() >= 0.05) & (wide[labels[1]].abs() >= 0.05))
    g0 = {label: {"saturation_pct_mean": float(d[d[G] == 0]["saturation_pct"].mean()),
                  "std_pixel_mean": float(d[d[G] == 0]["std_pixel"].mean())} for label, d in subsets.items()}
    return {"summary": summary, "correlations": wide, "sensitivity": sens, "by_guidance": by_g,
            "headline_guidance_0": g0, "rows": {k: int(len(v)) for k, v in subsets.items()}}


# ---------------------------------------------------------------- figures

def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK_2, "ytick.color": INK_2, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 9, "legend.frameon": False, "lines.linewidth": 1.5, "lines.markersize": 4,
    })
    return plt


def _ramp(n):
    if n <= 1:
        return [BLUE_RAMP[4]]
    return [BLUE_RAMP[round(k * (len(BLUE_RAMP) - 1) / (n - 1))] for k in range(n)]


def _log_steps(ax, steps):
    """Log step axis with a tick at every grid step; 12 and 25 go unlabeled so labels don't collide."""
    ax.set_xscale("log")
    ticks = sorted(steps)
    ax.set_xticks(ticks)
    ax.set_xticklabels(["" if int(s) in (12, 25) else str(int(s)) for s in ticks])
    ax.minorticks_off()


def figures(df, ref, spacing, conv, calib, figdir, judges, grid=None, grid_pairs=None):
    plt = _style()
    os.makedirs(figdir, exist_ok=True)
    saved = []
    A = df[df.arm == REFERENCE_ARM]
    guid = sorted(A.guidance.dropna().unique())
    colors = dict(zip(guid, _ramp(len(guid))))
    label = {"clip": "OpenAI CLIP score", "laion": "LAION CLIP score"}

    def save(fig, name):
        path = os.path.join(figdir, name)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(path)

    def noise_level(name):
        cols = [c for c in df.columns if c.startswith(f"{name}_p")]
        return df[df.arm == "noise"][cols].stack().median()

    for name in judges:
        if len(A):
            fig, ax = plt.subplots(figsize=(6.4, 4))
            for g in guid:
                m = A[A.guidance == g].groupby("steps")[f"{name}_score"].median()
                ax.plot(m.index, m.values, marker="o", color=colors[g], label=f"{g:g}")
            base = noise_level(name)
            ax.axhline(base, color=INK_2, linestyle="--", linewidth=1)
            ax.text(A.steps.max(), base, " decoded noise", va="bottom", ha="right", color=INK_2, fontsize=8)
            _log_steps(ax, A.steps.unique())
            ax.set_xlabel("Steps (PNDM, leading spacing)")
            ax.set_ylabel(f"{label[name]} (median over prompts and seeds)")
            ax.legend(title="Guidance", ncol=2, fontsize=8)
            save(fig, f"score_vs_steps_{name}.png")

        if len(spacing):
            fig, ax = plt.subplots(figsize=(6.4, 4))
            g75 = df[(df.guidance == 7.5) & (df.steps <= 10) & (df.arm != "noise")]
            for k, sched in enumerate(("pndm", "ddim")):
                for spacing_name, style in (("leading", "-"), ("trailing", "--")):
                    s = g75[g75.arm == f"{sched}-{spacing_name}"]
                    if len(s):
                        m = s.groupby("steps")[f"{name}_score"].median()
                        ax.plot(m.index, m.values, linestyle=style, marker="o", color=SERIES[k],
                                label=f"{sched.upper()}, {spacing_name}")
            base = noise_level(name)
            ticks = sorted(g75.steps.unique())
            ax.axhline(base, color=INK_2, linestyle=":", linewidth=1)
            ax.text(max(ticks), base, "decoded noise ", va="bottom", ha="right", color=INK_2, fontsize=8)
            ax.set_xticks(ticks)
            ax.set_xlabel("Steps")
            ax.set_ylabel(f"{label[name]} at guidance 7.5 (median)")
            ax.legend(fontsize=8)
            save(fig, f"spacing_low_steps_{name}.png")

        a50 = A[A.steps == REFERENCE_STEPS]
        if len(a50):
            fig, ax = plt.subplots(figsize=(6.4, 4))
            for k, p in enumerate(sorted(a50.prompt_index.dropna().unique())):
                m = a50[a50.prompt_index == p].groupby("guidance")[f"{name}_score"].median()
                ax.plot(m.index, m.values, marker="o", color=SERIES[k % len(SERIES)], label=f"Prompt {int(p)}")
            ax.set_xlabel("Guidance (50 steps, PNDM)")
            ax.set_ylabel(f"{label[name]} (median over seeds)")
            ax.legend(fontsize=8)
            save(fig, f"score_vs_guidance_{name}.png")

    r = ref[ref.arm == REFERENCE_ARM] if len(ref) else ref
    panels = [(f"{n}_cos", CONTENT_THRESHOLD, f"{label[n].replace(' score', '')} image cosine to 50 steps")
              for n in judges] + [("ssim", PIXEL_THRESHOLD, "SSIM to 50 steps")]
    if len(r):
        fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 3.8), sharex=True)
        for ax, (col, thr, ylabel) in zip(axes, panels):
            for g in guid:
                m = r[r.guidance == g].groupby("steps")[col].median()
                ax.plot(m.index, m.values, marker="o", color=colors[g], label=f"{g:g}")
            ax.axhline(thr, color=INK_2, linestyle="--", linewidth=1)
            _log_steps(ax, r.steps.unique())
            ax.set_xlabel("Steps (PNDM, leading spacing)")
            ax.set_ylabel(ylabel)
        axes[-1].legend(title="Guidance", ncol=2, fontsize=8)
        save(fig, "similarity_to_50_steps.png")

        # Every prompt-seed curve at every guidance, with the two calibration levels at 50 steps.
        short = {f"{n}_cos": f"{label[n].split(' CLIP')[0]} cosine" for n in judges}
        short["ssim"] = "SSIM"
        guid_r = sorted(r.guidance.unique())
        fig, axes = plt.subplots(len(panels), len(guid_r), figsize=(2.6 * len(guid_r), 2.3 * len(panels)),
                                 sharex=True, sharey="row", squeeze=False)
        kinds = (("same prompt, other seed", SERIES[1]), ("other prompt, same seed", SERIES[2]))
        handles = {}
        for col_i, g in enumerate(guid_r):
            cg = calib[calib.guidance == g] if len(calib) else calib
            for row_i, (col, thr, _) in enumerate(panels):
                ax = axes[row_i, col_i]
                rg = r[r.guidance == g]
                for _, curve in rg.groupby(["prompt_index", "seed"]):
                    curve = curve.sort_values("steps")
                    ax.plot(curve.steps, curve[col], color=INK_2, alpha=0.35, linewidth=0.8)
                m = rg.groupby("steps")[col].median()
                handles["median over prompts and seeds"] = ax.plot(m.index, m.values, color=SERIES[0],
                                                                   linewidth=1.8)[0]
                for kind, color in kinds:
                    kk = cg[cg.kind == kind] if len(cg) else cg
                    if len(kk):
                        ax.axhspan(kk[col].min(), kk[col].max(), color=color, alpha=0.25, linewidth=0)
                        handles[f"{kind} at 50 steps (median, range)"] = ax.axhline(
                            kk[col].median(), color=color, linewidth=1.2)
                handles["pre-stated threshold"] = ax.axhline(thr, color=INK, linestyle="--", linewidth=0.8)
                _log_steps(ax, [s for s in r.steps.unique() if s in (1, 3, 10, 30)] or r.steps.unique())
                if row_i == 0:
                    ax.set_title(f"guidance {g:g}", fontsize=9)
                if col_i == 0:
                    ax.set_ylabel(short[col])
                if row_i == len(panels) - 1:
                    ax.set_xlabel("Steps")
        fig.suptitle("Similarity to the 50-step image, every prompt and seed", y=1.06)
        fig.legend(list(handles.values()), list(handles), loc="upper center", ncol=2, fontsize=8,
                   bbox_to_anchor=(0.5, 1.03))
        save(fig, "calibrated_curves_to_50_steps.png")

    if len(conv):
        fig, ax = plt.subplots(figsize=(6.4, 4))
        lines = [(f"content_settled_step_{n}_or_50", f"Content, {label[n].split(' CLIP')[0]} (cosine ≥ {CONTENT_THRESHOLD})")
                 for n in judges] + [("pixels_settled_step_or_50", f"Pixels (SSIM ≥ {PIXEL_THRESHOLD})")]
        for k, (col, lab) in enumerate(lines):
            q = conv.groupby("guidance")[col].quantile([0.25, 0.5, 0.75]).unstack()
            ax.plot(q.index, q[0.5], marker="o", color=SERIES[k], label=lab)
            ax.fill_between(q.index, q[0.25], q[0.75], color=SERIES[k], alpha=0.15, linewidth=0)
        ax.set_xlabel("Guidance")
        ax.set_ylabel("Settled step (median, IQR; never = 50)")
        ax.legend(fontsize=8)
        save(fig, "settled_step_by_guidance.png")

    if grid is not None and len(grid):
        from matplotlib.colors import LinearSegmentedColormap

        cmap = LinearSegmentedColormap.from_list("blue", SEQUENTIAL)
        cmap.set_bad(GRID)
        maps = [(grid, f"{n}_score", f"grid_score_{n}.png", label[n]) for n in judges]
        maps.append((grid_pairs, "clip_cos", "grid_step_similarity.png", "OpenAI CLIP image cosine to the previous step"))
        for table, col, name, lab in maps:
            if table is None or len(table) == 0 or col not in table or table[col].isna().all():
                continue
            idx = "steps" if "steps" in table else "steps_to"
            piv = table.pivot_table(index=idx, columns="guidance", values=col)
            fig, ax = plt.subplots(figsize=(7, 5))
            im = ax.imshow(np.ma.masked_invalid(piv.values), origin="lower", aspect="auto", cmap=cmap,
                           extent=(piv.columns.min() - 0.5, piv.columns.max() + 0.5,
                                   piv.index.min() - 0.5, piv.index.max() + 0.5))
            ax.grid(False)
            ax.axhline(FIRST_DENOISED_STEP - 0.5, color=INK, linewidth=0.8, linestyle="--")
            fig.colorbar(im, ax=ax, shrink=0.85).set_label(lab)
            ax.set_xlabel("Guidance")
            ax.set_ylabel(f"Steps (below the dashed line: undenoised)")
            save(fig, name)
    return saved


# ---------------------------------------------------------------- smoke data

def make_smoke_results(folder, size=96):
    """A handful of synthetic images in the job's layout, a small February-style grid, and a
    grid metrics.csv: shapes that sharpen as steps grow, different noise per seed."""
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:size, 0:size] / size
    targets = {0: np.stack([0.9 * ((xx - .5) ** 2 + (yy - .5) ** 2 < .08), 0.3 + 0 * xx, 0.4 * yy], -1),
               1: np.stack([0.8 * xx, 0.5 * (yy > .6), 0.9 - 0.5 * xx], -1)}
    noise = {42: rng.random((size, size, 3)), 7: rng.random((size, size, 3))}
    prompts = {0: "Acrylic palette knife painting of a flower",
               1: "A photograph of a red fox sitting in fresh snow"}
    units = [("noise", None, None, None, s, None, 0) for s in (42, 7)]
    for p in (0, 1):
        for seed in (42, 7):
            for g in (7.5, 30.0):
                for n in (1, 2, 3, 10, 50):
                    units.append(("pndm-leading", "pndm", "leading", p, seed, g, n))
            for arm in ("pndm-trailing", "ddim-leading", "ddim-trailing"):
                for n in (1, 2, 10):
                    units.append((arm, arm.split("-")[0], arm.split("-")[1], p, seed, 7.5, n))
    for n in (1, 2, 3):
        units.append(("pndm-leading", "pndm", "leading", 0, 42, 0.0, n))

    def image(p, seed, g, n, spacing):
        w = 1.0 / (1 + n) if spacing == "leading" else 1.0 / (2 + 2 * n)
        return np.clip((1 - w) * targets[p] * (1 + g / 100) + w * noise[seed], 0, 1)

    for sub in ("units", "images", "latents"):
        os.makedirs(os.path.join(folder, sub), exist_ok=True)
    for arm, sched, spacing, p, seed, g, n in units:
        uid = f"noise_s{seed}" if arm == "noise" else f"{arm}_p{p}_s{seed}_g{g:04.1f}_n{n:03d}"
        img = noise[seed] if arm == "noise" else image(p, seed, g, n, spacing)
        Image.fromarray((img * 255).astype(np.uint8)).save(os.path.join(folder, "images", uid + ".png"))
        np.save(os.path.join(folder, "latents", uid + ".npy"),
                img[::8, ::8].transpose(2, 0, 1).astype(np.float16))
        rec = {"id": uid, "arm": arm, "scheduler": sched, "spacing": spacing, "prompt_index": p,
               "prompt": prompts.get(p), "seed": seed, "guidance": g, "steps": n,
               "unet_passes": n, "metrics": {"mean_pixel": float(img.mean())}}
        with open(os.path.join(folder, "units", uid + ".json"), "w") as f:
            json.dump(rec, f)

    # February-style grid: at guidance 0 it matches this run's prompt-0, seed-42 images except a
    # slight shift at 2 and 3 steps, so prediction 7's comparison has something to measure.
    grid = os.path.join(folder, "grid")
    for n in (1, 2, 3):
        for g in (0.0, 1.0):
            d = os.path.join(grid, f"steps_{n:03d}_guidance_{g:05.1f}")
            os.makedirs(d, exist_ok=True)
            img = image(0, 42, g, n, "leading")
            if n > 1:
                img = np.clip(img + 0.004 * n, 0, 1)
            Image.fromarray((img * 255).astype(np.uint8)).save(os.path.join(d, "final_hq.png"))
    rows = []
    for n in range(6):
        for g in (0.0, 1.0, 2.0):
            noisy = n < FIRST_DENOISED_STEP
            rows.append({"num_inference_steps": n, "guidance_scale": g,
                         "mean_pixel": 0.5 + 0.01 * n + rng.normal(0, 0.005),
                         "std_pixel": 0.3 - 0.1 * noisy + 0.01 * g,
                         "saturation_pct": (28.0 if noisy and g == 0 else 0.5 * g) + rng.random(),
                         "dynamic_range": 1.0, "colorfulness": 0.05 + 0.01 * g + rng.normal(0, 0.002),
                         "entropy": 7.0 + 0.1 * noisy - 0.05 * g + rng.normal(0, 0.01),
                         "generation_time_sec": 1.5 + 0.17 * n})
    metrics_csv = os.path.join(folder, "grid_metrics.csv")
    pd.DataFrame(rows).to_csv(metrics_csv, index=False)
    return folder, [grid], metrics_csv


# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", help="the job's results folder")
    ap.add_argument("--grid", nargs="*", default=[],
                    help="February grid image folders (images/individual), originals first")
    ap.add_argument("--grid-labels", nargs="*", default=None,
                    help="a short name for each --grid folder, written in place of its path "
                         "(default: the run folder's name)")
    ap.add_argument("--grid-metrics", help="the February run's data/metrics.csv")
    ap.add_argument("--out", required=True, help="analysis output folder")
    ap.add_argument("--cache-dir", help="where the image-embedding caches live (default: --out)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    ap.add_argument("--judges", default="clip,laion", help="CLIP judges to use (default clip,laion)")
    ap.add_argument("--smoke", action="store_true", help="a handful of synthetic images")
    args = ap.parse_args(argv)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    os.makedirs(args.out, exist_ok=True)
    if args.smoke:
        args.results, args.grid, args.grid_metrics = make_smoke_results(os.path.join(args.out, "_smoke_results"))
    if not args.results:
        raise SystemExit("--results is required (or --smoke)")
    judges = [j.strip() for j in args.judges.split(",") if j.strip()]
    unknown = [j for j in judges if j not in JUDGES]
    if unknown:
        raise SystemExit(f"Unknown judges: {unknown}; choose from {list(JUDGES)}")

    df = load_units(args.results)
    grid = load_grid(args.grid, args.grid_labels) if args.grid else None
    cache_dir = args.cache_dir or args.out
    os.makedirs(cache_dir, exist_ok=True)
    print(f"{len(df)} images from {args.results}"
          + (f"; {len(grid)} grid settings from {len(args.grid)} folder(s)" if grid is not None else ""), flush=True)
    order = sorted({int(p) for p in df["prompt_index"].dropna()})
    prompt_text = {int(p): t for p, t in zip(df["prompt_index"], df["prompt"]) if pd.notna(p)}
    emb, gemb, texts = {}, {}, {}
    for name in judges:
        judge = Judge(name, args.device, cache_dir)
        texts[name] = judge.text([prompt_text[p] for p in order]) if order else np.zeros((0, 768))
        emb[name] = judge.images(df["image"])
        if grid is not None:
            gemb[name] = judge.images(grid["image"])
        del judge
        gc.collect()

    df = score_units(df, emb, texts, order)
    pairs = step_pairs(df, emb)
    ref = to_reference(df, emb)
    spacing = spacing_pairs(df, emb)
    spacing_sum = spacing_summary(spacing, judges)
    conv = convergence(ref, judges) if len(ref) else pd.DataFrame()
    sat = guidance_saturation(df, judges)
    calib = calibration(df, emb)
    grid_pairs = grid_cmp = None
    if grid is not None:
        grid, grid_pairs, grid_cmp = grid_tables(grid, gemb, emb, texts, order, df)
    report = grid_report(args.grid_metrics, grid) if args.grid_metrics else None

    # Paths are written relative to the results folder (and each grid image to its own folder).
    tables = {"scores": relative_paths(df, ["image", "latent"], args.results), "step_pairs": pairs,
              "to_50_steps": ref, "spacing": spacing,
              "spacing_summary": spacing_sum, "settled_steps": conv, "guidance_saturation": sat,
              "calibration_50_steps": calib,
              "grid_scores": relative_paths(grid, ["image"], None) if grid is not None else None,
              "grid_step_pairs": grid_pairs, "grid_vs_this_run": grid_cmp}
    if report:
        tables.update({"grid_report_summary": report["summary"],
                       "grid_report_correlations": report["correlations"],
                       "grid_report_sensitivity": report["sensitivity"],
                       "grid_report_by_guidance": report["by_guidance"]})
        with open(os.path.join(args.out, "grid_report.json"), "w") as f:
            json.dump({"rows": report["rows"], "headline_guidance_0": report["headline_guidance_0"],
                       "correlation_sign_flips": report["correlations"][report["correlations"]["sign_flips"]]
                       [["a", "b"]].values.tolist()}, f, indent=2, default=float)
    for name, table in tables.items():
        if table is not None and len(table):
            table.to_csv(os.path.join(args.out, f"{name}.csv"), index=False)
    if len(calib):
        with open(os.path.join(args.out, "calibration_50_steps.json"), "w") as f:
            json.dump({"pooled": calibration_summary(calib, judges),
                       "by_guidance": {str(g): calibration_summary(calib, judges, g)
                                       for g in sorted(calib.guidance.unique())}}, f, indent=2, default=float)
    preds = check_predictions(df, spacing, conv, sat, calib, grid_cmp, judges)
    with open(os.path.join(args.out, "predictions.json"), "w") as f:
        json.dump(preds, f, indent=2, default=float)
    saved = figures(df, ref, spacing, conv, calib, os.path.join(args.out, "figures"), judges, grid, grid_pairs)
    for p in preds:
        verdict = {True: "held", False: "did not hold", None: "not testable here"}[p["held"]]
        print(f"Prediction {p['id']} ({p['judge'].split(' (')[0]}): {verdict}.")
    if report:
        h = report["headline_guidance_0"]
        print("Grid, guidance 0, mean clipped share: " + "; ".join(
            f"{k}: {v['saturation_pct_mean']:.2f}%" for k, v in h.items()))
    print(f"Tables and predictions.json in {args.out}; {len(saved)} figures in {args.out}/figures")
    return 0


if __name__ == "__main__":
    sys.exit(main())
