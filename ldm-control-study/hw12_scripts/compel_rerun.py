"""
GA17C rerun: Exp 4B and 4C with the Compel weights parsed and applied.

The logged Exp 4B and 4C prompts were written ["content", "style"].and(w1, w2).
Compel reads .and() and .blend() only after a parenthesized list, so each of
those strings was encoded as plain text at weight 1.0 and the weights never
reached the conditioning (see compel_weighting.py). This job regenerates the 36
Exp 4B and 4C rows, with prompts, weights, and seeds read from the committed
exp4 CSV, in two arms:

  blend  ("content", "style").blend(w1, w2): the two prompts encoded separately
         and mixed with the weights, token conditioning and pooled embedding
         alike: c = w1 * tau(content) + w2 * tau(style)
  and    ("content", "style").and(w1, w2): Compel's conjunction, the operator the
         logged prompts named; pooled embedding from the raw string, as Compel
         computes it

plus four check images encoded exactly as in the logged run, for comparison with
the logged images: the plain prompt and the logged bracketed (0.8, 0.2) prompt,
at seeds 42 and 123. 76 images in all.

Everything else follows the logged run: stabilityai/stable-diffusion-xl-base-1.0
(fp16 weights, float16), 30 steps, the pipeline's default guidance scale (5.0)
and size (1024 x 1024), no negative prompt (zeros), Compel with penultimate
hidden states and the pooled embedding of the second text encoder, and a
torch.Generator on the run device seeded per image.

Before generating, the script encodes every prompt and checks the conditioning
(preflight.json): the logged bracketed strings parse as one literal prompt; the
new strings parse to the unit's operator and weights; blend(1.0, 0.0) equals the
plain prompt exactly; each blend equals the weighted sum of its two prompts; and
in both arms the conditioning moves further from the unweighted reference as the
style weight grows. If any check fails, nothing is generated. The images are
made from the same tensors that were checked.

Each image is one unit, finished when units/<label>.json exists; the PNG is
written under a temporary name first and renamed into place. Finished units are
skipped on start. DONE.json is written when all units are done.

Usage:
  python compel_rerun.py --out RESULTS_DIR --device cuda
  python compel_rerun.py --out SMOKE_DIR --device cpu --smoke
  python compel_rerun.py --out CHECK_DIR --device cpu --check-only \\
      [--tokenizers DIR] [--text-encoder DIR] [--text-encoder-2 DIR]
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kamp_hw12 as K  # noqa: E402
from compel_weighting import SDXLPromptEncoder, difference, tensor_sha256  # noqa: E402
from hw12_data_utils import EXPERIMENTS_DIR, now_iso  # noqa: E402
from hw12_experiment_runner import make_generator  # noqa: E402

REPO_ID = K.COMPEL_MODEL_ID
REVISION = K.COMPEL_MODEL_REVISION
EXP4_CSV = EXPERIMENTS_DIR / "exp4_ga17c_compel" / "exp4_ga17c_compel.csv"
STYLE_TAGS = {"a van gogh painting": "vangogh", "a pencil sketch": "pencil", "a watercolor painting": "watercolor"}
ARMS = ("blend", "and")
CHECK_SEEDS = (42, 123)
CHECK_BRACKET_WEIGHTS = (0.8, 0.2)

# path in the model repo: (size in bytes, sha256 for the weight files)
MODEL_FILES = {
    "model_index.json": (609, None),
    "scheduler/scheduler_config.json": (479, None),
    "text_encoder/config.json": (565, None),
    "text_encoder/model.fp16.safetensors": (246144152, "660c6f5b1abae9dc498ac2d21e1347d2abdb0cf6c0c0c8576cd796491d9a6cdd"),
    "text_encoder_2/config.json": (575, None),
    "text_encoder_2/model.fp16.safetensors": (1389382176, "ec310df2af79c318e24d20511b601a591ca8cd4f1fce1d8dff822a356bcdb1f4"),
    "tokenizer/merges.txt": (524619, None),
    "tokenizer/special_tokens_map.json": (472, None),
    "tokenizer/tokenizer_config.json": (737, None),
    "tokenizer/vocab.json": (1059962, None),
    "tokenizer_2/merges.txt": (524619, None),
    "tokenizer_2/special_tokens_map.json": (460, None),
    "tokenizer_2/tokenizer_config.json": (725, None),
    "tokenizer_2/vocab.json": (1059962, None),
    "unet/config.json": (1680, None),
    "unet/diffusion_pytorch_model.fp16.safetensors": (5135149760, "83e012a805b84c7ca28e5646747c90a243c65c8ba4f070e2d7ddc9d74661e139"),
    "vae/config.json": (642, None),
    "vae/diffusion_pytorch_model.fp16.safetensors": (167335342, "bcb60880a46b63dea58e9bc591abe15f8350bde47b405f9c38f4be70c6161e68"),
}

RERUN_CSV_EXTRA = [
    "label", "arm", "operator_parsed", "weights_parsed", "conditioning_tokens",
    "cond_rel_l2_vs_plain", "pooled_rel_l2_vs_plain", "conditioning_sha256", "pooled_sha256",
    "encode_time_sec", "image_size", "steps_run", "png_sha256", "pixel_sha256",
    "logged_prompt_raw", "logged_image_path", "logged_generation_time_sec",
]


def log(msg):
    print(msg, flush=True)


def write_json_atomic(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ----------------------------------------------------------------------------- units

def read_logged_rows():
    with open(EXP4_CSV, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_units():
    """The 36 logged Exp 4B and 4C rows, in both arms, plus the four checks."""
    rows = read_logged_rows()
    sweep = [r for r in rows if r["sub_experiment"].startswith(("4b_", "4c_"))]
    plain_rows = {int(r["seed"]): r for r in rows if r["sub_experiment"] == "4a_baseline"}

    # The logged rows must be exactly the configuration kamp_hw12 defines, and
    # their prompts must be the bracketed strings.
    c = K.COMPEL_CONTENT_PROMPT
    expected = [("4b", c, K.COMPEL_STYLE_PROMPTS[0], w1, round(1.0 - w1, 1), s)
                for w1 in K.COMPEL_4B_CONTENT_WEIGHTS for s in K.SEEDS_2]
    expected += [("4c", c, st, w1, w2, s)
                 for st in K.COMPEL_STYLE_PROMPTS for (w1, w2) in K.COMPEL_4C_RATIOS for s in K.SEEDS_2]
    got = [(r["sub_experiment"][:2], r["content_prompt"], r["style_prompt"], float(r["weight_content"]),
            float(r["weight_style"]), int(r["seed"])) for r in sweep]
    if sorted(got, key=repr) != sorted(expected, key=repr):
        raise RuntimeError("Exp 4B/4C rows in the CSV differ from the configuration in kamp_hw12.py")
    for r in sweep:
        bracket = K.compel_pair_prompt(r["content_prompt"], r["style_prompt"], float(r["weight_content"]),
                                       float(r["weight_style"]), "and", brackets=True)
        if r["prompt_raw"] != bracket or int(r["num_inference_steps"]) != K.COMPEL_STEPS:
            raise RuntimeError(f"unexpected logged prompt or steps: {r['prompt_raw']!r}")

    def base(row, **kw):
        u = {"experiment": "exp4", "seed": int(row["seed"]), "content_prompt": row["content_prompt"],
             "style_prompt": row["style_prompt"], "weight_content": float(row["weight_content"]),
             "weight_style": float(row["weight_style"]), "num_inference_steps": K.COMPEL_STEPS,
             "logged_prompt_raw": row["prompt_raw"], "logged_image_path": row["image_path"],
             "logged_generation_time_sec": row["generation_time_sec"]}
        u.update(kw)
        return u

    units = []
    w1c, w2c = CHECK_BRACKET_WEIGHTS
    for seed in CHECK_SEEDS:
        pr = plain_rows[seed]
        units.append({"label": f"ga17c_check_plain_seed{seed}", "arm": "check", "experiment": "check",
                      "sub_experiment": "check_plain", "seed": seed, "prompt_raw": c, "content_prompt": c,
                      "style_prompt": "", "weight_content": "", "weight_style": "",
                      "num_inference_steps": K.COMPEL_STEPS, "logged_prompt_raw": pr["prompt_raw"],
                      "logged_image_path": pr["image_path"], "logged_generation_time_sec": pr["generation_time_sec"]})
        br = next(r for r in sweep if r["sub_experiment"] == f"4b_w{w1c:.1f}" and int(r["seed"]) == seed)
        units.append(base(br, label=f"ga17c_check_bracket_w{w1c:.1f}_seed{seed}", arm="check",
                          experiment="check", sub_experiment=f"check_bracket_w{w1c:.1f}",
                          prompt_raw=br["prompt_raw"]))
    for arm in ARMS:
        for r in sweep:
            w1, w2 = float(r["weight_content"]), float(r["weight_style"])
            if r["sub_experiment"].startswith("4b_"):
                sub = f"4b_{arm}_w{w1:.1f}"
            else:
                sub = f"4c_{arm}_{STYLE_TAGS[r['style_prompt']]}_{w1:.1f}"
            units.append(base(r, label=f"ga17c_{sub}_seed{r['seed']}", arm=arm, sub_experiment=sub,
                              prompt_raw=K.compel_pair_prompt(r["content_prompt"], r["style_prompt"], w1, w2, arm)))
    labels = [u["label"] for u in units]
    if len(set(labels)) != len(labels):
        raise RuntimeError("duplicate unit labels")
    return units, rows


# ----------------------------------------------------------------------------- conditioning checks

def encode_all(encoder, prompts):
    out = {}
    for p in prompts:
        if p in out:
            continue
        t0 = time.perf_counter()
        cond, pooled, info = encoder.encode(p)
        if cond.device.type == "cuda":
            torch.cuda.synchronize(cond.device)
        out[p] = {"cond": cond, "pooled": pooled, "info": info, "seconds": time.perf_counter() - t0}
    return out


def strictly_increasing(xs):
    return all(b > a for a, b in zip(xs, xs[1:]))


@torch.no_grad()
def conditioning_checks(encoder, units, logged_rows):
    """Encode every prompt and check that the weights are parsed and change the conditioning."""
    c = K.COMPEL_CONTENT_PROMPT
    bracket_prompts = sorted({r["prompt_raw"] for r in logged_rows if r["sub_experiment"].startswith(("4b_", "4c_"))})
    emphasis_prompts = [r["prompt_raw"] for r in logged_rows
                        if r["sub_experiment"].startswith("4a_") and int(r["seed"]) == 42]
    refs = [c, ""] + list(K.COMPEL_STYLE_PROMPTS)
    enc = encode_all(encoder, refs + [u["prompt_raw"] for u in units] + bracket_prompts + emphasis_prompts)
    plain = enc[c]
    is_half = plain["cond"].dtype in (torch.float16, torch.bfloat16)
    tol = 2e-3 if is_half else 1e-5
    checks, failures = {}, []

    def gate(name, ok, detail):
        checks[name] = {"passed": bool(ok), **detail}
        if not ok:
            failures.append(name)

    for k, v in enc.items():
        if not (torch.isfinite(v["cond"]).all() and torch.isfinite(v["pooled"]).all()):
            failures.append(f"non-finite conditioning for {k!r}")

    # 1. The logged bracketed strings are one literal prompt.
    lit = {p: enc[p]["info"] for p in bracket_prompts}
    ok = all(i["kind"] == "plain" and len(i["fragments"]) == 1 and len(i["fragments"][0]) == 1
             and i["fragments"][0][0][1] == 1.0 for i in lit.values())
    gate("logged_bracket_strings_are_one_literal_prompt", ok, {
        "count": len(lit),
        "example": {"prompt_raw": bracket_prompts[0], "parsed_as": lit[bracket_prompts[0]]["fragments"]}})

    # 2. The new strings parse to their unit's operator, prompts, and weights.
    bad = []
    for u in units:
        if u["arm"] not in ARMS:
            continue
        i = enc[u["prompt_raw"]]["info"]
        want = [u["weight_content"], u["weight_style"]]
        if i["kind"] != u["arm"] or i["prompts"] != [u["content_prompt"], u["style_prompt"]] or i["weights"] != want:
            bad.append({"label": u["label"], "parsed": i})
    gate("operators_parse_to_unit_weights", not bad, {"units": sum(u["arm"] in ARMS for u in units), "bad": bad})

    def pair(style, w1, w2, arm):
        return enc[K.compel_pair_prompt(c, style, w1, w2, arm)]

    van = K.COMPEL_STYLE_PROMPTS[0]
    w1s = K.COMPEL_4B_CONTENT_WEIGHTS                      # 1.0 ... 0.2
    w2s = [round(1.0 - w1, 1) for w1 in w1s]

    # 3. blend(1.0, 0.0) is the plain prompt, bit for bit.
    e = pair(van, 1.0, 0.0, "blend")
    gate("blend_1_0_equals_plain_prompt", torch.equal(e["cond"], plain["cond"]) and torch.equal(e["pooled"], plain["pooled"]),
         {"cond": difference(e["cond"], plain["cond"]), "pooled": difference(e["pooled"], plain["pooled"])})

    # 4. Each blend is the weighted sum of its two prompts' encodings.
    worst = {"cond_rel_l2": 0.0, "pooled_rel_l2": 0.0}
    for style in K.COMPEL_STYLE_PROMPTS:
        s = enc[style]
        for u in units:
            if u["arm"] != "blend" or u["style_prompt"] != style:
                continue
            got = enc[u["prompt_raw"]]
            w1, w2 = u["weight_content"], u["weight_style"]
            want_c = w1 * plain["cond"].float() + w2 * s["cond"].float()
            want_p = w1 * plain["pooled"].float() + w2 * s["pooled"].float()
            worst["cond_rel_l2"] = max(worst["cond_rel_l2"], difference(got["cond"], want_c)["rel_l2"])
            worst["pooled_rel_l2"] = max(worst["pooled_rel_l2"], difference(got["pooled"], want_p)["rel_l2"])
    gate("blend_is_weighted_sum_of_its_prompts", max(worst.values()) <= tol, {"tolerance_rel_l2": tol, **worst})

    # 5. The weights change the conditioning, more as the style weight grows.
    blend_series = [{"w": [w1, w2], "cond_vs_plain": difference(pair(van, w1, w2, "blend")["cond"], plain["cond"]),
                     "pooled_vs_plain": difference(pair(van, w1, w2, "blend")["pooled"], plain["pooled"])}
                    for w1, w2 in zip(w1s, w2s)]
    rc = [x["cond_vs_plain"]["rel_l2"] for x in blend_series]
    rp = [x["pooled_vs_plain"]["rel_l2"] for x in blend_series]
    ratio = [r / w2 for r, w2 in zip(rc[1:], w2s[1:])]
    gate("blend_moves_away_from_plain_as_style_weight_grows",
         rc[0] == 0.0 and rp[0] == 0.0 and strictly_increasing(rc) and strictly_increasing(rp),
         {"style_weights": w2s, "cond_rel_l2": rc, "pooled_rel_l2": rp,
          "cond_rel_l2_per_unit_style_weight": {"min": min(ratio), "max": max(ratio)}})

    and_ref = pair(van, 1.0, 0.0, "and")
    and_series = []
    for w1, w2 in zip(w1s, w2s):
        a = pair(van, w1, w2, "and")
        n = plain["cond"].shape[1]
        and_series.append({
            "w": [w1, w2], "tokens": int(a["cond"].shape[1]),
            "cond_vs_and_1_0": difference(a["cond"], and_ref["cond"]),
            "content_half_vs_plain": difference(a["cond"][:, :n], plain["cond"]),
            "style_half_vs_empty": difference(a["cond"][:, n:], enc[""]["cond"]),
            "pooled_vs_and_1_0": difference(a["pooled"], and_ref["pooled"]),
        })
    ra = [x["cond_vs_and_1_0"]["rel_l2"] for x in and_series]
    gate("and_moves_away_from_1_0_as_style_weight_grows", ra[0] == 0.0 and strictly_increasing(ra),
         {"style_weights": w2s, "cond_rel_l2": ra,
          "content_half_1_0_equals_plain": and_series[0]["content_half_vs_plain"]["max_abs"] == 0.0,
          "style_half_1_0_equals_empty_prompt": and_series[0]["style_half_vs_empty"]["max_abs"] == 0.0,
          "pooled_rel_l2_vs_1_0": [x["pooled_vs_and_1_0"]["rel_l2"] for x in and_series]})

    # Recorded, not gated: how far the logged bracketed strings and the 4A emphasis prompts move the conditioning.
    def bracket(w1, w2, style=van):
        return enc[K.compel_pair_prompt(c, style, w1, w2, "and", brackets=True)]
    b10 = bracket(1.0, 0.0)
    informational = {
        "logged_bracket_vs_its_1_0_string": [
            {"w": [w1, w2], "cond": difference(bracket(w1, w2)["cond"], b10["cond"]),
             "pooled": difference(bracket(w1, w2)["pooled"], b10["pooled"])} for w1, w2 in zip(w1s, w2s)],
        "logged_bracket_1_0_vs_plain": {"cond": difference(b10["cond"], plain["cond"]),
                                        "pooled": difference(b10["pooled"], plain["pooled"])},
        "blend_series_vs_plain": blend_series,
        "and_series": and_series,
        "emphasis_4a_vs_plain": [
            {"prompt_raw": p, "parsed": enc[p]["info"]["fragments"],
             "cond": difference(enc[p]["cond"], plain["cond"]),
             "pooled": difference(enc[p]["pooled"], plain["pooled"])} for p in emphasis_prompts],
    }
    prompts = {p: {"parsed": v["info"], "cond_shape": list(v["cond"].shape), "pooled_shape": list(v["pooled"].shape),
                   "cond_sha256": tensor_sha256(v["cond"]), "pooled_sha256": tensor_sha256(v["pooled"]),
                   "encode_seconds": round(v["seconds"], 4)} for p, v in enc.items()}
    return {"passed": not failures, "failures": failures, "dtype": str(plain["cond"].dtype).replace("torch.", ""),
            "device": str(plain["cond"].device), "checks": checks, "informational": informational,
            "prompts": prompts}, enc


# ----------------------------------------------------------------------------- model

def fetch_model():
    """Download the pinned model files (only those in MODEL_FILES) and check them."""
    from huggingface_hub import snapshot_download
    path = Path(snapshot_download(REPO_ID, revision=REVISION, allow_patterns=list(MODEL_FILES)))
    checked = {}
    for name, (size, sha) in MODEL_FILES.items():
        f = path / name
        if not f.exists() or f.stat().st_size != size:
            raise RuntimeError(f"{name}: missing or wrong size in {path}")
        if sha is not None and sha256_file(f) != sha:
            raise RuntimeError(f"{name}: sha256 does not match {REPO_ID}@{REVISION}")
        checked[name] = {"bytes": size, "sha256": sha}
    return path, checked


def bytes_to_unicode():
    """CLIP's (and GPT-2's) map from byte values to printable characters."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def build_tiny_tokenizer_files(folder, texts):
    """A small byte-level BPE vocabulary in CLIP's format, with whole-word merges for `texts`."""
    import re
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    chars = list(bytes_to_unicode().values())
    vocab = chars + [ch + "</w>" for ch in chars]
    merges = []
    words = sorted({w for t in texts for w in re.findall(r"[a-z]+", t.lower())})
    for w in words:
        parts = list(w[:-1]) + [w[-1] + "</w>"]
        left = parts[0]
        for right in parts[1:]:
            pair = f"{left} {right}"
            if pair not in merges:
                merges.append(pair)
                vocab.append(left + right)
            left = left + right
    vocab = list(dict.fromkeys(vocab)) + ["<|startoftext|>", "<|endoftext|>"]
    (folder / "vocab.json").write_text(json.dumps({t: i for i, t in enumerate(vocab)}), encoding="utf-8")
    (folder / "merges.txt").write_text("#version: 0.2\n" + "\n".join(merges) + "\n", encoding="utf-8")
    return len(vocab)


def build_tiny_sdxl(path, texts):
    """Save a randomly initialized, very small SDXL pipeline (for --smoke; no downloads).

    Same component classes as SDXL Base 1.0 and its scheduler settings, with far
    fewer weights: two CLIP text encoders (the second with a projection), a UNet
    with SDXL's text-and-time added conditioning, and an AutoencoderKL. The two
    tokenizers share a small CLIP-format vocabulary; the second pads with "!",
    as SDXL's does.
    """
    from diffusers import AutoencoderKL, EulerDiscreteScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
    path = Path(path)
    tok_dir = path.parent / (path.name + "_tokenizer_files")
    vocab_size = build_tiny_tokenizer_files(tok_dir, texts)
    tok1 = CLIPTokenizer.from_pretrained(str(tok_dir), pad_token="<|endoftext|>", model_max_length=77)
    tok2 = CLIPTokenizer.from_pretrained(str(tok_dir), pad_token="!", model_max_length=77)
    torch.manual_seed(0)
    te_cfg = dict(bos_token_id=0, eos_token_id=2, pad_token_id=1, hidden_size=32, intermediate_size=37,
                  layer_norm_eps=1e-05, num_attention_heads=4, num_hidden_layers=3, vocab_size=vocab_size,
                  max_position_embeddings=77, projection_dim=32)
    te1 = CLIPTextModel(CLIPTextConfig(hidden_act="quick_gelu", **te_cfg))
    te2 = CLIPTextModelWithProjection(CLIPTextConfig(hidden_act="gelu", **te_cfg))
    unet = UNet2DConditionModel(
        block_out_channels=(32, 64), layers_per_block=1, sample_size=16, in_channels=4, out_channels=4,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"), up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        attention_head_dim=(2, 4), use_linear_projection=True, addition_embed_type="text_time",
        addition_time_embed_dim=8, transformer_layers_per_block=(1, 1), projection_class_embeddings_input_dim=80,
        cross_attention_dim=64, norm_num_groups=1)
    vae = AutoencoderKL(block_out_channels=[16, 32], in_channels=3, out_channels=3,
                        down_block_types=["DownEncoderBlock2D"] * 2, up_block_types=["UpDecoderBlock2D"] * 2,
                        latent_channels=4, norm_num_groups=8, sample_size=32, scaling_factor=0.13025,
                        force_upcast=True)
    scheduler = EulerDiscreteScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear",
                                       num_train_timesteps=1000, prediction_type="epsilon", steps_offset=1,
                                       timestep_spacing="leading", interpolation_type="linear",
                                       use_karras_sigmas=False)
    pipe = StableDiffusionXLPipeline(vae=vae, text_encoder=te1, text_encoder_2=te2, tokenizer=tok1,
                                     tokenizer_2=tok2, unet=unet, scheduler=scheduler,
                                     force_zeros_for_empty_prompt=True, add_watermarker=False)
    pipe.save_pretrained(str(path), safe_serialization=True, variant="fp16")
    return path


def load_pipeline(source, device, dtype):
    from diffusers import DiffusionPipeline
    pipe = DiffusionPipeline.from_pretrained(str(source), torch_dtype=dtype, variant="fp16", add_watermarker=False)
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def load_text_parts(source, device, dtype, tokenizers=None, text_encoder=None, text_encoder_2=None):
    """Tokenizers and text encoders only, from the model folder or from other folders."""
    from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
    parts, sources = [], {}
    for name, sub in (("tokenizer", "tokenizer"), ("tokenizer_2", "tokenizer_2")):
        folder = Path(tokenizers) / sub if tokenizers else Path(source) / sub
        parts.append(CLIPTokenizer.from_pretrained(str(folder)))
        sources[name] = str(folder)
    encoders = []
    for name, cls, override in (("text_encoder", CLIPTextModel, text_encoder),
                                ("text_encoder_2", CLIPTextModelWithProjection, text_encoder_2)):
        if override:
            # A full CLIP model folder works too: take its text tower and projection size.
            from transformers import CLIPTextConfig
            cfg = CLIPTextConfig.from_pretrained(str(override))
            top = json.loads((Path(override) / "config.json").read_text(encoding="utf-8"))
            if top.get("model_type") == "clip" and top.get("projection_dim"):
                cfg.projection_dim = top["projection_dim"]
            m = cls.from_pretrained(str(override), config=cfg, torch_dtype=dtype)
            sources[name] = str(override)
        else:
            m = cls.from_pretrained(str(source), subfolder=name, variant="fp16", torch_dtype=dtype)
            sources[name] = f"{source}/{name}"
        encoders.append(m.to(device).eval())
    return parts, encoders, sources


def describe_parts(tokenizers, encoders, sources):
    return {
        "sources": sources,
        "tokenizers": [{"class": type(t).__name__, "vocab_size": len(t), "pad_token": t.pad_token,
                        "pad_token_id": t.pad_token_id, "model_max_length": t.model_max_length} for t in tokenizers],
        "text_encoders": [{"class": type(m).__name__, "hidden_size": m.config.hidden_size,
                           "layers": m.config.num_hidden_layers, "hidden_act": m.config.hidden_act,
                           "dtype": str(m.dtype).replace("torch.", "")} for m in encoders],
    }


# ----------------------------------------------------------------------------- environment

def environment(args, device):
    import accelerate
    import compel
    import diffusers
    import huggingface_hub
    import PIL
    import pyparsing
    import safetensors
    import tokenizers
    import transformers
    from importlib import metadata

    def version(mod, dist):
        return getattr(mod, "__version__", None) or metadata.version(dist)

    env = {
        "python": sys.version.split()[0], "platform": platform.platform(), "device": str(device),
        "versions": {"torch": torch.__version__, "diffusers": diffusers.__version__,
                     "transformers": transformers.__version__, "compel": version(compel, "compel"),
                     "pyparsing": pyparsing.__version__, "accelerate": accelerate.__version__,
                     "huggingface_hub": huggingface_hub.__version__, "safetensors": safetensors.__version__,
                     "tokenizers": tokenizers.__version__, "numpy": np.__version__, "pillow": PIL.__version__},
        "torch_cuda": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "model": {"repo_id": REPO_ID, "revision": REVISION, "variant": "fp16"},
        "seeds": {"per_unit": "torch.Generator(device).manual_seed(seed), seed from the logged CSV row",
                  "check_seeds": list(CHECK_SEEDS), "warm_up": 0},
        "generation": {"num_inference_steps": K.COMPEL_STEPS, "guidance_scale": "pipeline default (5.0)",
                       "size": "pipeline default (unet sample_size x vae scale factor)",
                       "negative_prompt": "none (zeros, force_zeros_for_empty_prompt)", "add_watermarker": False},
        "smoke": bool(args.smoke),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if device.type == "cuda":
        env["gpu"] = torch.cuda.get_device_name(device)
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                  "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
            env["nvidia_smi"] = out.stdout.strip()
        except (OSError, subprocess.SubprocessError) as e:
            env["nvidia_smi"] = f"unavailable: {e}"
    return env


# ----------------------------------------------------------------------------- running

def run_unit(pipe, unit, enc, out, device):
    label = unit["label"]
    e = enc[unit["prompt_raw"]]
    generator = make_generator(unit["seed"], device=device.type)
    t0 = time.perf_counter()
    image = pipe(prompt_embeds=e["cond"], pooled_prompt_embeds=e["pooled"],
                 num_inference_steps=unit["num_inference_steps"], generator=generator).images[0]
    elapsed = time.perf_counter() - t0
    png = out / "images" / f"{label}.png"
    tmp = png.with_name(png.name + ".tmp")
    image.save(tmp, format="PNG")
    os.replace(tmp, png)
    rec = {k: unit[k] for k in ("label", "arm", "experiment", "sub_experiment", "seed", "prompt_raw",
                                "content_prompt", "style_prompt", "weight_content", "weight_style",
                                "num_inference_steps", "logged_prompt_raw", "logged_image_path",
                                "logged_generation_time_sec")}
    rec.update({
        "operator_parsed": e["info"]["kind"], "weights_parsed": e["info"]["weights"],
        "prompts_parsed": e["info"]["prompts"], "conditioning_tokens": int(e["cond"].shape[1]),
        "conditioning_sha256": tensor_sha256(e["cond"]), "pooled_sha256": tensor_sha256(e["pooled"]),
        "encode_time_sec": round(e["seconds"], 4), "generation_time_sec": round(elapsed, 3),
        "image_file": f"images/{label}.png", "image_size": list(image.size), "steps_run": unit["num_inference_steps"],
        "png_sha256": sha256_file(png), "pixel_sha256": hashlib.sha256(image.convert("RGB").tobytes()).hexdigest(),
        "dtype": str(pipe.unet.dtype).replace("torch.", ""), "checkpoint": REPO_ID, "revision": REVISION,
        "timestamp": now_iso(),
    })
    write_json_atomic(out / "units" / f"{label}.json", rec)
    return rec


def write_table(out, units, records, preflight):
    header = ["experiment", "sub_experiment", "script", "seed", "prompt_raw", "content_prompt", "style_prompt",
              "weight_content", "weight_style", "token_emphasis", "approximate_scale_factor", "num_inference_steps",
              "image_path", "generation_time_sec", "timestamp"] + RERUN_CSV_EXTRA
    with open(out / "exp4_rerun.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for u in units:
            r = records[u["label"]]
            dist = preflight["unit_distances"].get(u["label"], {})
            w.writerow({
                "experiment": r["experiment"], "sub_experiment": r["sub_experiment"], "script": "GA17C",
                "seed": r["seed"], "prompt_raw": r["prompt_raw"], "content_prompt": r["content_prompt"],
                "style_prompt": r["style_prompt"], "weight_content": r["weight_content"],
                "weight_style": r["weight_style"], "token_emphasis": "", "approximate_scale_factor": "",
                "num_inference_steps": r["num_inference_steps"], "image_path": r["image_file"],
                "generation_time_sec": r["generation_time_sec"], "timestamp": r["timestamp"],
                "label": r["label"], "arm": r["arm"], "operator_parsed": r["operator_parsed"],
                "weights_parsed": " ".join(str(x) for x in r["weights_parsed"]),
                "conditioning_tokens": r["conditioning_tokens"],
                "cond_rel_l2_vs_plain": dist.get("cond_rel_l2_vs_plain", ""),
                "pooled_rel_l2_vs_plain": dist.get("pooled_rel_l2_vs_plain", ""),
                "conditioning_sha256": r["conditioning_sha256"], "pooled_sha256": r["pooled_sha256"],
                "encode_time_sec": r["encode_time_sec"], "image_size": "x".join(str(x) for x in r["image_size"]),
                "steps_run": r["steps_run"], "png_sha256": r["png_sha256"], "pixel_sha256": r["pixel_sha256"],
                "logged_prompt_raw": r["logged_prompt_raw"], "logged_image_path": r["logged_image_path"],
                "logged_generation_time_sec": r["logged_generation_time_sec"],
            })


def unit_distances(units, enc):
    """Relative L2 distance of each unit's conditioning from the plain prompt's (same token count only)."""
    plain = enc[K.COMPEL_CONTENT_PROMPT]
    out = {}
    for u in units:
        e = enc[u["prompt_raw"]]
        d = {"pooled_rel_l2_vs_plain": round(difference(e["pooled"], plain["pooled"])["rel_l2"], 6)}
        if e["cond"].shape == plain["cond"].shape:
            d["cond_rel_l2_vs_plain"] = round(difference(e["cond"], plain["cond"])["rel_l2"], 6)
        out[u["label"]] = d
    return out


def warm_up(pipe, enc, device):
    """One short generation, discarded, so the first logged time excludes start-up work."""
    e = enc[K.COMPEL_CONTENT_PROMPT]
    t0 = time.perf_counter()
    pipe(prompt_embeds=e["cond"], pooled_prompt_embeds=e["pooled"], num_inference_steps=2,
         generator=make_generator(0, device=device.type))
    return round(time.perf_counter() - t0, 3)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="results folder")
    ap.add_argument("--device", default="cuda", choices=["cuda", "mps", "cpu"])
    ap.add_argument("--smoke", action="store_true", help="random tiny SDXL pipeline, float32; no downloads")
    ap.add_argument("--check-only", action="store_true",
                    help="encode every prompt and run the conditioning checks; no UNet, VAE, or images")
    ap.add_argument("--tokenizers", help="with --check-only: folder holding tokenizer/ and tokenizer_2/")
    ap.add_argument("--text-encoder", help="with --check-only: folder for the first text encoder")
    ap.add_argument("--text-encoder-2", help="with --check-only: folder for the second text encoder")
    ap.add_argument("--threads", type=int, default=2, help="CPU threads when --device is cpu or mps")
    args = ap.parse_args()

    t_start = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if args.device != "cuda":
        torch.set_num_threads(args.threads)

    units, logged_rows = load_units()
    n = len(units)
    log(f"units: {n} ({sum(u['arm'] == 'check' for u in units)} checks, "
        f"{sum(u['arm'] == 'blend' for u in units)} blend, {sum(u['arm'] == 'and' for u in units)} and)")

    if args.smoke:
        source = out / "smoke_model"
        if not (source / "model_index.json").exists():
            texts = [u["prompt_raw"] for u in units] + [r["prompt_raw"] for r in logged_rows]
            build_tiny_sdxl(source, texts)
        model_files = {"smoke": "randomly initialized tiny SDXL pipeline"}
        dtype = torch.float32                     # float16 is not supported for every op on the CPU
    elif args.check_only and args.tokenizers and args.text_encoder and args.text_encoder_2:
        source, model_files = None, {"check_only": "tokenizers and text encoders from the given folders"}
        dtype = torch.float16 if device.type == "cuda" else torch.float32
    else:
        todo = args.check_only or any(not (out / "units" / f"{u['label']}.json").exists() for u in units)
        source, model_files = fetch_model() if todo else (None, {})
        dtype = torch.float16 if device.type == "cuda" else torch.float32

    env = environment(args, device)
    env["model"]["files"] = model_files
    env["dtype"] = str(dtype).replace("torch.", "")

    if args.check_only:
        tokenizers, encoders, sources = load_text_parts(source, device, dtype, args.tokenizers,
                                                        args.text_encoder, args.text_encoder_2)
        encoder = SDXLPromptEncoder(tokenizers, encoders)
        t0 = time.time()
        pre, enc = conditioning_checks(encoder, units, logged_rows)
        pre["unit_distances"] = unit_distances(units, enc)
        pre["parts"] = describe_parts(tokenizers, encoders, sources)
        pre["environment"] = env
        pre["seconds"] = round(time.time() - t0, 2)
        write_json_atomic(out / "preflight.json", pre)
        log(summarize(pre))
        sys.exit(0 if pre["passed"] else 2)

    (out / "images").mkdir(exist_ok=True)
    (out / "units").mkdir(exist_ok=True)
    records = {}
    for u in units:
        p = out / "units" / f"{u['label']}.json"
        if p.exists():
            records[u["label"]] = json.loads(p.read_text(encoding="utf-8"))

    if len(records) < n:
        pipe = load_pipeline(source, device, dtype)
        encoder = SDXLPromptEncoder.from_pipeline(pipe)
        pre, enc = conditioning_checks(encoder, units, logged_rows)
        pre["unit_distances"] = unit_distances(units, enc)
        pre["parts"] = describe_parts([pipe.tokenizer, pipe.tokenizer_2], [pipe.text_encoder, pipe.text_encoder_2],
                                      {"pipeline": str(source)})
        write_json_atomic(out / "preflight.json", pre)
        log(summarize(pre))
        if not pre["passed"]:
            log("preflight failed: no images generated")
            sys.exit(2)
        env["warm_up_seconds"] = warm_up(pipe, enc, device)
        write_json_atomic(out / "env.json", env)
        with open(out / "env_history.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(env) + "\n")
        for k, u in enumerate(units, 1):
            label = u["label"]
            if label in records:
                log(f"[{k}/{n}] {label} skipped (already done)")
                continue
            # The conditioning must be the tensor the checks saw.
            if tensor_sha256(enc[u["prompt_raw"]]["cond"]) != pre["prompts"][u["prompt_raw"]]["cond_sha256"]:
                raise RuntimeError(f"{label}: conditioning changed after the checks")
            t0 = time.time()
            records[label] = run_unit(pipe, u, enc, out, device)
            log(f"[{k}/{n}] {label} {time.time() - t0:.1f}s")
    pre = json.loads((out / "preflight.json").read_text(encoding="utf-8"))
    write_table(out, units, records, pre)
    pixels = [records[u["label"]]["pixel_sha256"] for u in units]
    write_json_atomic(out / "DONE.json", {
        "units_total": n, "units_done": len(records), "distinct_images": len(set(pixels)),
        "preflight_passed": pre["passed"], "wall_seconds_this_start": round(time.time() - t_start, 1),
        "generation_seconds_total": round(sum(r["generation_time_sec"] for r in records.values()), 3),
        "versions": env["versions"], "torch_cuda": env["torch_cuda"], "gpu": env.get("gpu"),
        "model": {"repo_id": REPO_ID, "revision": REVISION}, "smoke": bool(args.smoke),
    })
    log(f"done: {len(records)}/{n} units; {len(set(pixels))} distinct images")


def summarize(pre):
    lines = [f"preflight: {'passed' if pre['passed'] else 'FAILED'} ({pre['dtype']}, {pre['device']})"]
    for name, c in pre["checks"].items():
        lines.append(f"  {'ok  ' if c['passed'] else 'FAIL'} {name}")
    b = pre["checks"]["blend_moves_away_from_plain_as_style_weight_grows"]
    lines.append("  blend, rel. L2 from the plain prompt by style weight "
                 + ", ".join(f"{w}: {r:.4f}" for w, r in zip(b["style_weights"], b["cond_rel_l2"])))
    lines.append("  blend pooled, same " + ", ".join(f"{w}: {r:.4f}" for w, r in zip(b["style_weights"], b["pooled_rel_l2"])))
    a = pre["checks"]["and_moves_away_from_1_0_as_style_weight_grows"]
    lines.append("  and, rel. L2 from and(1.0, 0.0) by style weight "
                 + ", ".join(f"{w}: {r:.4f}" for w, r in zip(a["style_weights"], a["cond_rel_l2"])))
    lit = pre["informational"]["logged_bracket_vs_its_1_0_string"]
    lines.append("  logged bracketed strings, rel. L2 from the (1.0, 0.0) string "
                 + ", ".join(f"{x['w'][1]}: {x['cond']['rel_l2']:.4f}" for x in lit))
    lp = pre["informational"]["logged_bracket_1_0_vs_plain"]
    lines.append(f"  logged bracketed (1.0, 0.0) string vs plain prompt: cond {lp['cond']['rel_l2']:.4f}, "
                 f"pooled {lp['pooled']['rel_l2']:.4f}")
    if pre["failures"]:
        lines.append("  failures: " + "; ".join(pre["failures"]))
    return "\n".join(lines)


if __name__ == "__main__":
    main()
