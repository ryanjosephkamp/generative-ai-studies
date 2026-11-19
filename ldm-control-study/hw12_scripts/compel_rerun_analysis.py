"""
Measurements for the GA17C rerun (compel_rerun.py), run on a CPU afterward.

For each arm (blend, and), sub-experiment, and seed, how far each image is from
the arm's (1.0, 0.0) image and from the plain-prompt image of the same seed:
mean absolute pixel difference on the 0 to 255 scale over pixels and channels,
at the images' own size, and SSIM on grayscale at 256 x 256. Spearman's rank
correlation between the style weight and the distance from the plain prompt
(nine weights per arm and seed). The same measurements for the logged March
2026 images (bracketed prompts), when their folder is given.

Checks: each check image against the logged image with the same prompt string
and seed, and pairs that share their conditioning (blend (1.0, 0.0) and the
plain prompt; the van Gogh rows of 4C and 4B), which are identical if the run
is deterministic.

With --clip (a local CLIP model folder), cosine similarity of every image to
the content prompt and to each style prompt.

Writes <out>/per_image.csv, tables.md, report.json, and figures/*.png.

Usage:
  python compel_rerun_analysis.py --rerun RESULTS_DIR [--logged GROUP_C_RESULTS_DIR] [--clip CLIP_DIR]
  python compel_rerun_analysis.py --selftest
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kamp_hw12 as K  # noqa: E402

SSIM_SIZE = 256
STYLE_TAGS = {"a van gogh painting": "vangogh", "a pencil sketch": "pencil", "a watercolor painting": "watercolor"}


# ----------------------------------------------------------------------------- measures

def load_rgb(path, size=None):
    im = Image.open(path).convert("RGB")
    if size is not None and im.size != size:
        im = im.resize(size, Image.BICUBIC)
    return np.asarray(im, dtype=np.float64)


def load_gray(path):
    im = Image.open(path).convert("L")
    if im.size != (SSIM_SIZE, SSIM_SIZE):
        im = im.resize((SSIM_SIZE, SSIM_SIZE), Image.BICUBIC)
    return np.asarray(im, dtype=np.float64)


def mean_abs_diff(a_path, b_path):
    """Mean |a - b| at a's size (b resized with bicubic if its size differs)."""
    a = load_rgb(a_path)
    b = load_rgb(b_path, size=(a.shape[1], a.shape[0]))
    return float(np.abs(a - b).mean())


def ssim_gray(a_path, b_path):
    from skimage.metrics import structural_similarity
    return float(structural_similarity(load_gray(a_path), load_gray(b_path), data_range=255))


def spearman(x, y):
    """Spearman's rank correlation (average ranks for ties)."""
    def ranks(v):
        v = np.asarray(v, dtype=float)
        order = v.argsort()
        r = np.empty(len(v))
        r[order] = np.arange(len(v), dtype=float)
        for val in np.unique(v):
            idx = v == val
            r[idx] = r[idx].mean()
        return r
    rx, ry = ranks(x), ranks(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / den) if den > 0 else float("nan")


def pixels_identical(a_path, b_path):
    a, b = Image.open(a_path).convert("RGB"), Image.open(b_path).convert("RGB")
    return a.size == b.size and a.tobytes() == b.tobytes()


class ClipScorer:
    def __init__(self, folder):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.model = CLIPModel.from_pretrained(str(folder)).eval()
        self.proc = CLIPProcessor.from_pretrained(str(folder))
        self.texts = [K.COMPEL_CONTENT_PROMPT] + list(K.COMPEL_STYLE_PROMPTS)
        with torch.no_grad():
            t = self.proc(text=self.texts, return_tensors="pt", padding=True)
            e = self.model.get_text_features(**t)
            e = e if torch.is_tensor(e) else e.pooler_output
            self.text_emb = e / e.norm(dim=-1, keepdim=True)

    def __call__(self, path):
        torch = self.torch
        with torch.no_grad():
            px = self.proc(images=Image.open(path).convert("RGB"), return_tensors="pt")
            e = self.model.get_image_features(**px)
            e = e if torch.is_tensor(e) else e.pooler_output
            e = e / e.norm(dim=-1, keepdim=True)
            sims = (e @ self.text_emb.T)[0].tolist()
        return dict(zip(self.texts, sims))


# ----------------------------------------------------------------------------- data

def rerun_units(rerun):
    units = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((rerun / "units").glob("*.json"))]
    for u in units:
        u["path"] = rerun / u["image_file"]
        u["source"] = "rerun"
    return units


def logged_units(logged):
    """The logged Exp 4 rows (4A baseline, 4B, 4C) whose images exist in the given folder."""
    out = []
    with open(K.EXPERIMENTS_DIR / "exp4_ga17c_compel" / "exp4_ga17c_compel.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sub = r["sub_experiment"]
            if not (sub == "4a_baseline" or sub.startswith(("4b_", "4c_"))):
                continue
            p = logged / r["image_path"]
            if not p.exists():
                continue
            w1 = float(r["weight_content"]) if r["weight_content"] else None
            w2 = float(r["weight_style"]) if r["weight_style"] else None
            if sub == "4a_baseline":
                arm, new_sub = "logged_plain", "plain"
            elif sub.startswith("4b_"):
                arm, new_sub = "bracket", f"4b_bracket_w{w1:.1f}"
            else:
                arm, new_sub = "bracket", f"4c_bracket_{STYLE_TAGS[r['style_prompt']]}_{w1:.1f}"
            out.append({"label": f"logged_{Path(r['image_path']).stem}", "arm": arm, "sub_experiment": new_sub,
                        "seed": int(r["seed"]), "prompt_raw": r["prompt_raw"], "style_prompt": r["style_prompt"],
                        "weight_content": w1, "weight_style": w2, "path": p, "source": "logged",
                        "image_file": r["image_path"]})
    return out


# ----------------------------------------------------------------------------- analysis

def analyze(rerun, logged=None, clip=None, out=None):
    rerun = Path(rerun)
    out = Path(out) if out else rerun / "analysis"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    units = rerun_units(rerun)
    by_label = {u["label"]: u for u in units}
    plain = {u["seed"]: u for u in units if u["sub_experiment"] == "check_plain"}
    logged_list = logged_units(Path(logged)) if logged else []
    logged_plain = {u["seed"]: u for u in logged_list if u["arm"] == "logged_plain"}
    scorer = ClipScorer(clip) if clip else None

    rows = []
    groups = {}   # (source, arm, sub, seed) -> list of (w2, row)

    def add(u, ref_plain):
        row = {"source": u["source"], "label": u["label"], "arm": u["arm"], "sub_experiment": u["sub_experiment"],
               "seed": u["seed"], "style_prompt": u.get("style_prompt", ""),
               "weight_content": u.get("weight_content", ""), "weight_style": u.get("weight_style", ""),
               "image": str(u["image_file"]), "size": "x".join(str(s) for s in Image.open(u["path"]).size)}
        if ref_plain is not None:
            row["mad_vs_plain"] = round(mean_abs_diff(u["path"], ref_plain["path"]), 3)
            row["ssim_vs_plain"] = round(ssim_gray(u["path"], ref_plain["path"]), 4)
        if scorer is not None:
            sims = scorer(u["path"])
            row["clip_content"] = round(sims[K.COMPEL_CONTENT_PROMPT], 4)
            for st, tag in STYLE_TAGS.items():
                row[f"clip_{tag}"] = round(sims[st], 4)
        rows.append(row)
        return row

    for u in units:
        r = add(u, plain.get(u["seed"]))
        if u["arm"] in ("blend", "and"):
            groups.setdefault(("rerun", u["arm"], u["sub_experiment"][:2], u["style_prompt"], u["seed"]), []).append((u, r))
    for u in logged_list:
        r = add(u, logged_plain.get(u["seed"]) if u["arm"] == "bracket" else None)
        if u["arm"] == "bracket":
            groups.setdefault(("logged", "bracket", u["sub_experiment"][:2], u["style_prompt"], u["seed"]), []).append((u, r))

    # Distance from the (1.0, 0.0) image (4B) or the 0.8 image (4C) of the same arm and seed.
    for key, members in groups.items():
        members.sort(key=lambda m: -m[0]["weight_content"])
        ref = members[0][0]
        for u, r in members:
            r["ref_label"] = ref["label"]
            r["mad_vs_ref"] = round(mean_abs_diff(u["path"], ref["path"]), 3)
            r["ssim_vs_ref"] = round(ssim_gray(u["path"], ref["path"]), 4)

    report = {"rerun": rerun.name, "logged": Path(logged).name if logged else None, "clip": model_label(clip),
              "images": len(rows), "series": [], "checks": [], "determinism": []}

    for key, members in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        src, arm, sub, style, seed = key
        w2 = [m[0]["weight_style"] for m in members]
        s = {"source": src, "arm": arm, "sub": sub, "style": style, "seed": seed, "style_weights": w2,
             "mad_vs_ref": [m[1]["mad_vs_ref"] for m in members],
             "ssim_vs_ref": [m[1]["ssim_vs_ref"] for m in members]}
        if all("mad_vs_plain" in m[1] for m in members):
            s["mad_vs_plain"] = [m[1]["mad_vs_plain"] for m in members]
            s["ssim_vs_plain"] = [m[1]["ssim_vs_plain"] for m in members]
            s["spearman_style_weight_vs_mad_plain"] = round(spearman(w2, s["mad_vs_plain"]), 3)
        if scorer is not None and style:
            tag = STYLE_TAGS[style]
            s["clip_style"] = [m[1][f"clip_{tag}"] for m in members]
            s["clip_content"] = [m[1]["clip_content"] for m in members]
            s["spearman_style_weight_vs_clip_style"] = round(spearman(w2, s["clip_style"]), 3)
        report["series"].append(s)

    # Check images against the logged images with the same prompt string and seed.
    if logged_list:
        logged_by_file = {str(u["image_file"]): u for u in logged_list}
        for u in units:
            if u["arm"] != "check":
                continue
            lu = logged_by_file.get(u["logged_image_path"])
            if lu is None:
                continue
            a = Image.open(u["path"]).size
            b = Image.open(lu["path"]).size
            report["checks"].append({
                "label": u["label"], "logged_image": u["logged_image_path"], "sizes": [list(a), list(b)],
                "compared_at": list(a), "mad": round(mean_abs_diff(u["path"], lu["path"]), 3),
                "ssim": round(ssim_gray(u["path"], lu["path"]), 4),
                "pixels_identical": pixels_identical(u["path"], lu["path"])})

    # Pairs that share their conditioning.
    pairs = []
    for seed, p in plain.items():
        b = by_label.get(f"ga17c_4b_blend_w1.0_seed{seed}")
        if b:
            pairs.append((b, p))
    for arm in ("blend", "and"):
        for w1 in (0.8, 0.5, 0.2):
            for seed in K.SEEDS_2:
                a = by_label.get(f"ga17c_4c_{arm}_vangogh_{w1:.1f}_seed{seed}")
                b = by_label.get(f"ga17c_4b_{arm}_w{w1:.1f}_seed{seed}")
                if a and b:
                    pairs.append((a, b))
    for a, b in pairs:
        report["determinism"].append({
            "a": a["label"], "b": b["label"], "same_conditioning": a["conditioning_sha256"] == b["conditioning_sha256"]
            and a["pooled_sha256"] == b["pooled_sha256"], "pixels_identical": a["pixel_sha256"] == b["pixel_sha256"],
            "mad": round(mean_abs_diff(a["path"], b["path"]), 3)})

    cols = sorted({k for r in rows for k in r}, key=lambda k: (k not in rows[0], k))
    with open(out / "per_image.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (out / "tables.md").write_text(tables_md(report), encoding="utf-8")
    figures(units, logged_list, out / "figures")
    return report


def model_label(folder):
    """A Hugging Face cache snapshot folder as "<repo id>@<revision>"; otherwise the folder's name."""
    if not folder:
        return None
    parts = Path(folder).parts
    for i, part in enumerate(parts):
        if part.startswith("models--") and i + 2 < len(parts) and parts[i + 1] == "snapshots":
            return part[len("models--"):].replace("--", "/") + "@" + parts[i + 2]
    return Path(folder).name


def fmt(xs, nd=2):
    return " | ".join(f"{x:.{nd}f}" if isinstance(x, (int, float)) else str(x) for x in xs)


def tables_md(report):
    L = ["# GA17C rerun: measurements", "",
         "Mean |difference| is on the 0 to 255 scale over pixels and channels, at the images' own size; "
         "SSIM is on grayscale at 256 x 256. \"Plain\" is the plain-prompt image of the same seed and source. "
         "\"Ref\" is the (1.0, 0.0) image of the same arm and seed for 4B, and the 0.8 image for 4C.", ""]
    for sub in ("4b", "4c"):
        series = [s for s in report["series"] if s["sub"] == sub]
        if not series:
            continue
        L += [f"## Exp {sub.upper()}", ""]
        for s in series:
            head = f"### {s['source']}, {s['arm']}, {s['style'] or ''} seed {s['seed']}".replace(",  seed", ", seed")
            L += [head, "", "| | " + " | ".join(f"{w:.1f}" for w in s["style_weights"]) + " |",
                  "|---|" + "---|" * len(s["style_weights"])]
            L.append("| Mean abs. diff. from ref | " + fmt(s["mad_vs_ref"]) + " |")
            L.append("| SSIM with ref | " + fmt(s["ssim_vs_ref"], 3) + " |")
            if "mad_vs_plain" in s:
                L.append("| Mean abs. diff. from plain | " + fmt(s["mad_vs_plain"]) + " |")
                L.append("| SSIM with plain | " + fmt(s["ssim_vs_plain"], 3) + " |")
            if "clip_style" in s:
                L.append("| CLIP similarity to the style prompt | " + fmt(s["clip_style"], 4) + " |")
                L.append("| CLIP similarity to the content prompt | " + fmt(s["clip_content"], 4) + " |")
            L.append("")
            extra = []
            if "spearman_style_weight_vs_mad_plain" in s:
                extra.append(f"Spearman, style weight vs. difference from plain: {s['spearman_style_weight_vs_mad_plain']}")
            if "spearman_style_weight_vs_clip_style" in s:
                extra.append(f"Spearman, style weight vs. CLIP style similarity: {s['spearman_style_weight_vs_clip_style']}")
            if extra:
                L += ["; ".join(extra) + ".", ""]
    if report["checks"]:
        L += ["## Check images against the logged images", "", "| Check | Logged image | Mean abs. diff. | SSIM | Identical pixels |",
              "|---|---|---|---|---|"]
        for c in report["checks"]:
            L.append(f"| {c['label']} | {c['logged_image']} | {c['mad']:.2f} | {c['ssim']:.3f} | {c['pixels_identical']} |")
        L.append("")
    if report["determinism"]:
        L += ["## Pairs with the same prompt string and seed", "",
              "| Image | Image | Same conditioning | Identical pixels | Mean abs. diff. |", "|---|---|---|---|---|"]
        for d in report["determinism"]:
            L.append(f"| {d['a']} | {d['b']} | {d['same_conditioning']} | {d['pixels_identical']} | {d['mad']:.2f} |")
        L.append("")
    return "\n".join(L) + "\n"


def figures(units, logged_list, folder):
    """Contact sheets: 4B by weight (rows: seeds) and 4C by style and weight, per arm."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def sheet(cells, rows, cols, row_labels, col_labels, title, path):
        fig, axes = plt.subplots(len(rows), len(cols), figsize=(1.6 * len(cols), 1.75 * len(rows) + 0.5), squeeze=False)
        for i, rk in enumerate(rows):
            for j, ck in enumerate(cols):
                ax = axes[i][j]
                ax.set_xticks([])
                ax.set_yticks([])
                p = cells.get((rk, ck))
                if p is not None:
                    ax.imshow(Image.open(p).convert("RGB").resize((256, 256), Image.BICUBIC))
                if i == 0:
                    ax.set_title(col_labels[j], fontsize=7)
                if j == 0:
                    ax.set_ylabel(row_labels[i], fontsize=7)
        fig.suptitle(title, fontsize=9)
        fig.tight_layout()
        fig.savefig(path, dpi=110)
        plt.close(fig)

    w1s = K.COMPEL_4B_CONTENT_WEIGHTS
    col_labels = [f"({w1:.1f}, {1 - w1:.1f})" for w1 in w1s]
    sources = {"blend": [u for u in units if u["arm"] == "blend"], "and": [u for u in units if u["arm"] == "and"],
               "bracket": [u for u in logged_list if u["arm"] == "bracket"]}
    for arm, us in sources.items():
        b = {(u["seed"], round(u["weight_content"], 1)): u["path"] for u in us if u["sub_experiment"].startswith("4b_")}
        if b:
            sheet(b, K.SEEDS_2, [round(w, 1) for w in w1s], [f"seed {s}" for s in K.SEEDS_2], col_labels,
                  f"Exp 4B, {arm}: (content, style) weights", folder / f"ga17c_4b_{arm}.png")
        c = {((u["style_prompt"], u["seed"]), round(u["weight_content"], 1)): u["path"]
             for u in us if u["sub_experiment"].startswith("4c_")}
        if c:
            rows = [(st, s) for st in K.COMPEL_STYLE_PROMPTS for s in K.SEEDS_2]
            sheet(c, rows, [w1 for w1, _ in K.COMPEL_4C_RATIOS], [f"{STYLE_TAGS[st]}, seed {s}" for st, s in rows],
                  [f"({w1}, {w2})" for w1, w2 in K.COMPEL_4C_RATIOS], f"Exp 4C, {arm}: (content, style) weights",
                  folder / f"ga17c_4c_{arm}.png")


# ----------------------------------------------------------------------------- self-test

def selftest():
    import tempfile
    ok = []
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        rng = np.random.default_rng(0)
        a = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        Image.fromarray(a).save(d / "a.png")
        Image.fromarray(a).save(d / "a2.png")
        Image.fromarray(np.clip(a.astype(int) + 10, 0, 255).astype(np.uint8)).save(d / "b.png")
        ok.append(("identical images: difference 0", mean_abs_diff(d / "a.png", d / "a2.png") == 0.0))
        ok.append(("identical images: SSIM 1", abs(ssim_gray(d / "a.png", d / "a2.png") - 1.0) < 1e-12))
        ok.append(("identical images: pixels identical", pixels_identical(d / "a.png", d / "a2.png")))
        exp = float(np.abs(np.clip(a.astype(int) + 10, 0, 255) - a.astype(int)).mean())
        ok.append(("shift by 10: difference as computed directly", abs(mean_abs_diff(d / "b.png", d / "a.png") - exp) < 1e-9))
    ok.append(("Spearman of a monotone series is 1", spearman([0, 1, 2, 3], [1, 4, 9, 16]) == 1.0))
    ok.append(("Spearman of a reversed series is -1", spearman([0, 1, 2, 3], [4, 3, 2, 1]) == -1.0))
    ok.append(("Spearman with ties", abs(spearman([1, 2, 3, 4], [1, 1, 2, 2]) - 0.894427191) < 1e-6))
    for name, passed in ok:
        print(("ok   " if passed else "FAIL ") + name)
    return all(p for _, p in ok)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rerun", help="results folder of compel_rerun.py")
    ap.add_argument("--logged", help="logged GA17C results folder (group_c_results), read only")
    ap.add_argument("--clip", help="local CLIP model folder for similarity scores")
    ap.add_argument("--out", help="output folder (default: <rerun>/analysis)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if not args.rerun:
        ap.error("--rerun is required")
    try:
        import torch
        torch.set_num_threads(args.threads)
    except ImportError:
        pass
    report = analyze(args.rerun, args.logged, args.clip, args.out)
    print(f"{report['images']} images measured; {len(report['series'])} series; "
          f"{len(report['checks'])} checks against logged images; {len(report['determinism'])} same-conditioning pairs")


if __name__ == "__main__":
    main()
