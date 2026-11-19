"""
MusicLDM rerun with normalized CLAP text embeddings.

Regenerates MusicLDM's 70 result rows (Exp 1 to 7; 55 distinct settings) with
the prompts, step counts, lengths, guidance scales, and seeds read from the
committed experiment CSVs, so the settings are the logged ones. The pipeline is
loaded through hw15_experiment_runner.load_pipeline, whose MusicLDM patch now
L2-normalizes the CLAP text embedding. Exp 1 was unseeded; here it uses seed 0,
which no other row uses, so it stays a distinct clip.

Two check clips at the default settings (10 steps, 5 s, guidance 2.0, techno
prompt, seed 42):
  check_unfixed_default_seed42   without the normalization (the code path of the
                                 logged run), float16
  check_float32_default_seed42   with the normalization, float32

Each unit records the April 2026 values of its row (original_* columns) when
the committed CSVs still hold the April rows; once they hold this rerun's rows
(output_audio_path under musicldm_rerun/), those columns are left blank.

The full run uses float16 and needs a CUDA GPU; --smoke runs on the CPU.

Each clip is one unit. A unit is finished when units/<label>.json exists; its
WAV is written first under a temporary name and renamed into place. On start,
finished units are skipped. When all units are done, the script writes the
per-experiment CSVs in the original column layout, all_units.csv, and DONE.json.

Model files: ucsd-reach/musicldm at a pinned revision, safetensors weights,
configs, and tokenizer only (16 files, 1,962,535,221 bytes), checked by size and,
for the weights, by sha256.

Usage:
  python musicldm_rerun.py --out RESULTS_DIR --device cuda
  python musicldm_rerun.py --out SMOKE_DIR --device cpu --smoke
"""

import argparse
import csv
import gc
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
import kamp_hw15 as K  # noqa: E402
import hw15_experiment_runner as R  # noqa: E402
from hw15_analysis_utils import compute_spectral_centroid  # noqa: E402
from hw15_data_utils import EXPERIMENTS_DIR, SAMPLE_RATE, get_audio_stats, now_iso, save_audio  # noqa: E402

PIPELINE = "musicldm"
REPO_ID = K.PIPELINE_CONFIGS[PIPELINE]["checkpoint"]
REVISION = K.PIPELINE_CONFIGS[PIPELINE]["revision"]
EXP1_SEED = 0
RERUN_PATH_PREFIX = "musicldm_rerun/"   # output_audio_path of rows written by this rerun
SMOKE_STEP_CAP = 12

# path in the model repo: (size in bytes, sha256 for the weight files)
MODEL_FILES = {
    "model_index.json": (521, None),
    "feature_extractor/preprocessor_config.json": (541, None),
    "scheduler/scheduler_config.json": (507, None),
    "text_encoder/config.json": (801, None),
    "text_encoder/model.safetensors": (776327432, "ae69f555e7f1a2333b8e684c9fa8233f44a47bbadf76d484f941b74f74d2753d"),
    "tokenizer/merges.txt": (456318, None),
    "tokenizer/special_tokens_map.json": (280, None),
    "tokenizer/tokenizer.json": (2108774, None),
    "tokenizer/tokenizer_config.json": (494, None),
    "tokenizer/vocab.json": (798293, None),
    "unet/config.json": (1736, None),
    "unet/diffusion_pytorch_model.safetensors": (740228912, "853d0ef1d61cbf5d682872322ea8b761ba3d2f85bfbccd58363bd6b2f837268f"),
    "vae/config.json": (558, None),
    "vae/diffusion_pytorch_model.safetensors": (221530308, "16e0c6c7c34e459c19500cc15cf538e6331db14969ea15917caa9b0966e44fd4"),
    "vocoder/config.json": (654, None),
    "vocoder/model.safetensors": (221079092, "96d71d2d13cb853f00f4f382fc1b338649ff458ee791c862443842a2223e7547"),
}

EXPERIMENT_CSVS = [
    "group_a_audio_diffusion/exp1_baselines/exp1_baselines.csv",
    "group_a_audio_diffusion/exp2_step_count/exp2_step_count.csv",
    "group_a_audio_diffusion/exp3_guidance_scale/exp3_guidance_scale.csv",
    "group_a_audio_diffusion/exp4_prompt_variation/exp4_prompt_variation.csv",
    "group_b_duration_seed_cross/exp5_duration/exp5_duration.csv",
    "group_b_duration_seed_cross/exp6_seed_reproducibility/exp6_seed_reproducibility.csv",
    "group_b_duration_seed_cross/exp7_cross_pipeline/exp7_cross_pipeline.csv",
]

# Exp 7's MusicLDM settings, chosen in the April run as the step count and
# guidance with the highest mean RMS in Exp 2 and 3 (Group B notebook cell 7).
EXP7_STEPS, EXP7_GUIDANCE = 200, 7.5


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

def load_units():
    """MusicLDM rows of the seven committed CSVs as units, plus the two checks."""
    units = []
    for rel in EXPERIMENT_CSVS:
        with open(EXPERIMENTS_DIR / rel, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            header = reader.fieldnames
            for row in reader:
                if row["pipeline"] != PIPELINE:
                    continue
                seeded = row["seed"] != ""
                from_rerun = row["output_audio_path"].startswith(RERUN_PATH_PREFIX)
                units.append({
                    "label": Path(row["output_audio_path"]).stem,
                    "csv": rel,
                    "csv_header": header,
                    "original_row": row,
                    "april_row": None if from_rerun else row,
                    "experiment": row["experiment"],
                    "prompt": row["prompt"],
                    "prompt_tag": row.get("prompt_tag") or "techno_baseline",
                    "num_inference_steps": int(row["num_inference_steps"]),
                    "audio_length_in_s": float(row["audio_length_in_s"]),
                    "guidance_scale": float(row["guidance_scale"]),
                    "seed": int(row["seed"]) if seeded else EXP1_SEED,
                    "seed_note": (f"unseeded in the April run; seed {EXP1_SEED} here"
                                  if row["experiment"] == "exp1_baselines" else ""),
                    "run_index": int(row["run_index"]) if row.get("run_index") else None,
                    "clap_text_normalized": True,
                    "dtype": "float16",
                })
    cfg = K.PIPELINE_CONFIGS[PIPELINE]
    default = dict(prompt=K.PROMPT_BANK["techno_baseline"], prompt_tag="techno_baseline",
                   num_inference_steps=cfg["default_steps"], audio_length_in_s=cfg["default_duration"],
                   guidance_scale=cfg["default_guidance"], seed=42, seed_note="", run_index=None,
                   csv=None, csv_header=None, original_row=None, april_row=None)
    checks = [
        dict(default, label="check_unfixed_default_seed42", experiment="check_unfixed",
             clap_text_normalized=False, dtype="float16"),
        dict(default, label="check_float32_default_seed42", experiment="check_float32",
             clap_text_normalized=True, dtype="float32"),
    ]
    # The unfixed check runs first (it uses the float16 pipeline and shows the
    # size of the fix early); the float32 check runs last, on its own pipeline.
    return [checks[0]] + units + [checks[1]]


def check_against_constants(units):
    """Confirm the CSV rows are exactly the configurations kamp_hw15 defines."""
    cfg = K.PIPELINE_CONFIGS[PIPELINE]
    s, d, g = cfg["default_steps"], cfg["default_duration"], cfg["default_guidance"]
    techno = K.PROMPT_BANK["techno_baseline"]
    seeds = K.DEFAULT_SEEDS
    expected = [("exp1_baselines", techno, s, d, g, EXP1_SEED, None)]
    expected += [("exp2_step_count", techno, st, d, g, sd, None) for st in K.STEP_COUNT_VALUES for sd in seeds]
    expected += [("exp3_guidance_scale", techno, s, d, gv, sd, None) for gv in K.GUIDANCE_SCALE_VALUES for sd in seeds]
    expected += [("exp4_prompt_variation", p, s, d, g, sd, None) for p in K.PROMPT_BANK.values() for sd in seeds]
    expected += [("exp5_duration", techno, s, dv, g, sd, None) for dv in K.DURATION_VALUES for sd in seeds]
    expected += [("exp6_seed_reproducibility", techno, s, d, g, sd, r) for sd in seeds for r in (1, 2)]
    expected += [("exp7_cross_pipeline", K.PROMPT_BANK[t], EXP7_STEPS, d, EXP7_GUIDANCE, 42, None)
                 for t in ("techno_baseline", "jazz_piano", "ambient_synth")]
    got = [(u["experiment"], u["prompt"], u["num_inference_steps"], u["audio_length_in_s"], u["guidance_scale"],
            u["seed"], u["run_index"]) for u in units if u["csv"]]
    if sorted(got, key=repr) != sorted(expected, key=repr):
        raise RuntimeError("MusicLDM rows in the CSVs differ from the configurations in kamp_hw15.py")
    distinct = {k[1:6] for k in got}
    return {"rows": len(got), "distinct_settings": len(distinct)}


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


def build_tiny_musicldm(path):
    """Save a randomly initialized, very small MusicLDM pipeline (for --smoke; no downloads).

    Same component classes as ucsd-reach/musicldm, with far fewer weights: a
    UNet2DConditionModel with a class-embedding projection, an AutoencoderKL,
    a ClapModel and its RoBERTa tokenizer, a DDIMScheduler, and a HiFi-GAN
    vocoder at 16 kHz with 160x upsampling.
    """
    from diffusers import AutoencoderKL, DDIMScheduler, MusicLDMPipeline, UNet2DConditionModel
    from tokenizers import ByteLevelBPETokenizer
    from transformers import (ClapAudioConfig, ClapConfig, ClapFeatureExtractor, ClapModel, ClapTextConfig,
                              RobertaTokenizer, SpeechT5HifiGan, SpeechT5HifiGanConfig)
    path = Path(path)
    tok_dir = path.parent / (path.name + "_tokenizer_files")
    tok_dir.mkdir(parents=True, exist_ok=True)
    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator(list(K.PROMPT_BANK.values()) * 20, vocab_size=300, min_frequency=1,
                            special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"])
    bpe.save_model(str(tok_dir))
    tokenizer = RobertaTokenizer(vocab=str(tok_dir / "vocab.json"), merges=str(tok_dir / "merges.txt"),
                                 model_max_length=77)
    torch.manual_seed(0)
    unet = UNet2DConditionModel(
        block_out_channels=(8, 16), layers_per_block=1, sample_size=32, in_channels=4, out_channels=4,
        down_block_types=("DownBlock2D", "DownBlock2D"), up_block_types=("UpBlock2D", "UpBlock2D"),
        cross_attention_dim=16, norm_num_groups=4, class_embed_type="simple_projection",
        projection_class_embeddings_input_dim=16, class_embeddings_concat=True)
    vae = AutoencoderKL(block_out_channels=[8, 16], in_channels=1, out_channels=1,
                        down_block_types=["DownEncoderBlock2D"] * 2, up_block_types=["UpDecoderBlock2D"] * 2,
                        latent_channels=4, norm_num_groups=4)
    text_cfg = ClapTextConfig(bos_token_id=0, eos_token_id=2, pad_token_id=1, hidden_size=16, intermediate_size=32,
                              num_attention_heads=2, num_hidden_layers=1, vocab_size=320,
                              max_position_embeddings=80, projection_dim=16)
    audio_cfg = ClapAudioConfig(spec_size=64, window_size=4, num_mel_bins=64, intermediate_size=37, depths=[1, 1],
                                num_attention_heads=[2, 2], num_hidden_layers=2, hidden_size=16, patch_size=2,
                                patch_stride=2, patch_embed_input_channels=4, projection_dim=16)
    text_encoder = ClapModel(ClapConfig(text_config=text_cfg.to_dict(), audio_config=audio_cfg.to_dict(),
                                        projection_dim=16))
    vocoder = SpeechT5HifiGan(SpeechT5HifiGanConfig(
        model_in_dim=8, sampling_rate=16000, upsample_initial_channel=32, upsample_rates=[5, 4, 2, 2, 2],
        upsample_kernel_sizes=[10, 8, 4, 4, 4], resblock_kernel_sizes=[3], resblock_dilation_sizes=[[1, 3]],
        normalize_before=False))
    # Larger vocoder weights so the random pipeline produces audible, varied output.
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in vocoder.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.2)
    scheduler = DDIMScheduler(beta_start=0.0015, beta_end=0.0195, beta_schedule="scaled_linear",
                              clip_sample=False, set_alpha_to_one=False)
    pipe = MusicLDMPipeline(vae=vae, text_encoder=text_encoder, tokenizer=tokenizer,
                            feature_extractor=ClapFeatureExtractor(), unet=unet, scheduler=scheduler,
                            vocoder=vocoder)
    pipe.save_pretrained(str(path), safe_serialization=True)
    return path


def load_musicldm(source, device, dtype):
    pipe = R.load_pipeline(PIPELINE, K.PIPELINE_CONFIGS, device, source=source, torch_dtype=dtype)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def warm_up(pipe, device):
    """One short generation, discarded, so the first logged time excludes start-up work."""
    t0 = time.perf_counter()
    R.run_pipeline_call(pipe, K.PROMPT_BANK["techno_baseline"], 2, 5.0, 2.0, seed=0, device=device)
    return time.perf_counter() - t0


@torch.no_grad()
def preflight(pipe, device):
    """Norms of the CLAP text embedding with and without the fix, and a check that the
    fixed vector equals the library's own normalized text features."""
    te = pipe.text_encoder
    res = {}
    for name, text in (("techno_prompt", K.PROMPT_BANK["techno_baseline"]), ("empty_string", "")):
        tok = pipe.tokenizer([text], padding="max_length", max_length=pipe.tokenizer.model_max_length,
                             truncation=True, return_tensors="pt")
        ids, mask = tok.input_ids.to(device), tok.attention_mask.to(device)
        fixed = R.clap_text_embeds(te, ids, mask, normalize=True).float()
        unfixed = R.clap_text_embeds(te, ids, mask, normalize=False).float()
        lib = te.get_text_features(ids, attention_mask=mask)
        lib_type = type(lib).__name__
        lib = (lib if torch.is_tensor(lib) else lib.pooler_output).float()
        res[name] = {
            "norm_without_fix": float(unfixed.norm()), "norm_with_fix": float(fixed.norm()),
            "cosine_fixed_vs_unfixed": float(torch.nn.functional.cosine_similarity(fixed, unfixed).item()),
            "max_abs_diff_fixed_vs_get_text_features": float((fixed - lib).abs().max()),
            "get_text_features_returns": lib_type,
        }
    return res


# ----------------------------------------------------------------------------- environment

def environment(args, device, dtype_note):
    import accelerate
    import diffusers
    import huggingface_hub
    import matplotlib
    import safetensors
    import scipy
    import tokenizers
    import transformers
    env = {
        "python": sys.version.split()[0], "platform": platform.platform(), "device": str(device),
        "versions": {"torch": torch.__version__, "diffusers": diffusers.__version__,
                     "transformers": transformers.__version__, "accelerate": accelerate.__version__,
                     "huggingface_hub": huggingface_hub.__version__, "safetensors": safetensors.__version__,
                     "tokenizers": tokenizers.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
                     "matplotlib": matplotlib.__version__},
        "torch_cuda": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "model": {"repo_id": REPO_ID, "revision": REVISION},
        "seeds": {"per_unit": "torch.Generator(device).manual_seed(seed) from the CSV row",
                  "exp1": EXP1_SEED, "warm_up": 0},
        "dtype": dtype_note,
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

def run_unit(pipe, unit, out, device, step_cap):
    label = unit["label"]
    steps = unit["num_inference_steps"] if step_cap is None else min(unit["num_inference_steps"], step_cap)
    pipe._clap_normalize_text = unit["clap_text_normalized"]
    try:
        audio, elapsed = R.run_pipeline_call(pipe, unit["prompt"], steps, unit["audio_length_in_s"],
                                             unit["guidance_scale"], seed=unit["seed"], device=device)
    finally:
        pipe._clap_normalize_text = True
    wav = out / "audio" / f"{label}.wav"
    tmp = wav.with_name(wav.name + ".tmp")
    save_audio(audio, tmp, SAMPLE_RATE)
    os.replace(tmp, wav)
    stats = get_audio_stats(audio, SAMPLE_RATE)
    centroid = compute_spectral_centroid(audio, SAMPLE_RATE)
    orig = unit["april_row"] or {}
    rec = {k: unit[k] for k in ("label", "experiment", "prompt", "prompt_tag", "num_inference_steps",
                                "audio_length_in_s", "guidance_scale", "seed", "seed_note", "run_index",
                                "clap_text_normalized", "dtype", "csv")}
    rec.update({
        "pipeline": PIPELINE, "checkpoint": REPO_ID, "revision": REVISION, "steps_run": steps,
        "dtype_run": str(pipe.unet.dtype).replace("torch.", ""),
        "audio_file": f"audio/{label}.wav", "wav_sha256": sha256_file(wav), "sample_rate": SAMPLE_RATE,
        "waveform_samples": stats["sample_count"], "waveform_duration_sec": stats["duration_sec"],
        "waveform_rms": stats["rms"], "max_amplitude": stats["max_amplitude"],
        "spectral_centroid_hz": round(centroid, 2), "generation_time_sec": round(elapsed, 3),
        "timestamp": now_iso(),
        "original_waveform_rms": orig.get("waveform_rms", ""),
        "original_spectral_centroid_hz": orig.get("spectral_centroid_hz", ""),
        "original_generation_time_sec": orig.get("generation_time_sec", ""),
    })
    write_json_atomic(out / "units" / f"{label}.json", rec)
    return rec


def write_tables(out, units, records):
    """Per-experiment CSVs in the original column layout, and all_units.csv."""
    csv_dir = out / "csv"
    csv_dir.mkdir(exist_ok=True)
    by_csv = {}
    for u in units:
        if u["csv"]:
            by_csv.setdefault(u["csv"], []).append(u)
    for rel, us in by_csv.items():
        header = us[0]["csv_header"]
        path = csv_dir / Path(rel).name
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=header)
            w.writeheader()
            for u in us:
                r = records[u["label"]]
                row = dict(u["original_row"])
                row.update({
                    "seed": r["seed"], "output_audio_path": r["audio_file"], "output_spectrogram_path": "",
                    "sample_rate": r["sample_rate"], "waveform_samples": r["waveform_samples"],
                    "waveform_duration_sec": r["waveform_duration_sec"], "waveform_rms": r["waveform_rms"],
                    "generation_time_sec": r["generation_time_sec"], "timestamp": r["timestamp"],
                })
                if "spectral_centroid_hz" in header:
                    row["spectral_centroid_hz"] = r["spectral_centroid_hz"]
                if "actual_vs_requested_duration_ratio" in header:
                    row["actual_vs_requested_duration_ratio"] = round(
                        r["waveform_duration_sec"] / r["audio_length_in_s"], 4)
                w.writerow({k: row.get(k, "") for k in header})
    cols = ["label", "experiment", "prompt_tag", "num_inference_steps", "steps_run", "audio_length_in_s",
            "guidance_scale", "seed", "seed_note", "run_index", "clap_text_normalized", "dtype", "dtype_run",
            "audio_file", "wav_sha256", "sample_rate", "waveform_samples", "waveform_duration_sec", "waveform_rms",
            "max_amplitude", "spectral_centroid_hz", "generation_time_sec", "timestamp", "original_waveform_rms",
            "original_spectral_centroid_hz", "original_generation_time_sec", "prompt", "csv"]
    with open(out / "all_units.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for u in units:
            r = records[u["label"]]
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="results folder")
    ap.add_argument("--device", default="cuda", choices=["cuda", "mps", "cpu"])
    ap.add_argument("--smoke", action="store_true",
                    help=f"random tiny pipeline, float32, steps capped at {SMOKE_STEP_CAP}; no downloads")
    ap.add_argument("--threads", type=int, default=2, help="CPU threads when --device is cpu or mps")
    args = ap.parse_args()
    if not args.smoke and args.device != "cuda":
        ap.error("the full run uses float16, which needs --device cuda; use --smoke to test on the CPU")

    t_start = time.time()
    out = Path(args.out)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    (out / "units").mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if args.device != "cuda":
        torch.set_num_threads(args.threads)

    units = load_units()
    counts = check_against_constants(units)
    log(f"units: {len(units)} ({counts['rows']} MusicLDM rows, {counts['distinct_settings']} distinct settings, 2 checks)")
    todo = [u for u in units if not (out / "units" / f"{u['label']}.json").exists()]

    if args.smoke:
        source = out / "smoke_model"
        if not (source / "model_index.json").exists():
            build_tiny_musicldm(source)
        model_files = {"smoke": "randomly initialized tiny MusicLDM pipeline"}
        half, step_cap = torch.float32, SMOKE_STEP_CAP          # float16 does not run on the CPU
        dtype_note = "float32 throughout (smoke on CPU); the GPU job uses float16 and one float32 check"
    else:
        source, model_files = (fetch_model() if todo else (None, {}))
        half, step_cap = torch.float16, None
        dtype_note = "float16, except check_float32_default_seed42 in float32"

    env = environment(args, device, dtype_note)
    env["model"]["files"] = model_files
    env["units"] = counts
    if args.smoke:
        env["smoke_step_cap"] = step_cap
    records = {}
    for u in units:
        p = out / "units" / f"{u['label']}.json"
        if p.exists():
            records[u["label"]] = json.loads(p.read_text(encoding="utf-8"))

    pipe = None
    n = len(units)
    for k, u in enumerate(units, 1):
        label = u["label"]
        if label in records:
            log(f"[{k}/{n}] {label} skipped (already done)")
            continue
        want = torch.float32 if u["dtype"] == "float32" else half
        if pipe is None or pipe.unet.dtype != want or getattr(pipe, "_loaded_dtype", None) != u["dtype"]:
            if pipe is not None:
                del pipe
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            pipe = load_musicldm(source, device, want)
            pipe._loaded_dtype = u["dtype"]
            env.setdefault("warm_up_seconds", {})[u["dtype"]] = warm_up(pipe, device)
            if u["dtype"] == "float16" or args.smoke:
                write_json_atomic(out / "preflight.json", preflight(pipe, device))
            write_json_atomic(out / "env.json", env)
            with open(out / "env_history.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(env) + "\n")
        t0 = time.time()
        rec = run_unit(pipe, u, out, device, step_cap)
        records[label] = rec
        log(f"[{k}/{n}] {label} {time.time() - t0:.1f}s rms {rec['waveform_rms']:.4f} "
            f"centroid {rec['spectral_centroid_hz']:.0f} Hz")

    if not (out / "env.json").exists():
        write_json_atomic(out / "env.json", env)
    write_tables(out, units, records)
    config_hashes = [records[u["label"]]["wav_sha256"] for u in units if u["csv"]]
    write_json_atomic(out / "DONE.json", {
        "units_total": n, "units_done": len(records), "musicldm_rows": counts["rows"],
        "distinct_settings": counts["distinct_settings"], "distinct_wavs_among_rows": len(set(config_hashes)),
        "wall_seconds_this_start": time.time() - t_start,
        "generation_seconds_total": sum(r["generation_time_sec"] for r in records.values()),
        "versions": env["versions"], "torch_cuda": env["torch_cuda"], "gpu": env.get("gpu"),
        "model": {"repo_id": REPO_ID, "revision": REVISION}, "smoke": bool(args.smoke),
    })
    log(f"done: {len(records)}/{n} units; {len(set(config_hashes))} distinct WAVs among {counts['rows']} rows")


if __name__ == "__main__":
    main()
