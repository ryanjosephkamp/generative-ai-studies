"""How long does a Stable Diffusion image depend on the step count, at each guidance value? (GPU job)

Generates Stable Diffusion 1.5 images over prompts, seeds, guidance values, step counts, and
scheduler arms (PNDM and DDIM, leading and trailing timestep spacing), with the denoising loop,
starting noise, guidance formula, decoding, and pixel metrics of sd_experiment.py. Each image is
one unit: a PNG, its final latent (.npy), and a JSON record, written under temporary names and
renamed into place. A rerun skips finished units, so the job can be stopped and started again.

Usage:
    python convergence_study.py --out RESULTS --device cuda
    python convergence_study.py --out /tmp/smoke --device cpu --smoke
"""

import argparse
import datetime
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import torch
from PIL import Image

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from sd_experiment import (  # noqa: E402
    compute_image_metrics, decode_latents, generate_base_latent, prepare_text_embeddings,
)

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
MODEL_REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
MODEL_FILES = [
    "model_index.json",
    "scheduler/scheduler_config.json",
    "text_encoder/config.json",
    "text_encoder/model.fp16.safetensors",
    "tokenizer/merges.txt",
    "tokenizer/special_tokens_map.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json",
    "unet/config.json",
    "unet/diffusion_pytorch_model.fp16.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.fp16.safetensors",
]
PACKAGES = ["torch", "diffusers", "transformers", "accelerate", "huggingface_hub", "tokenizers",
            "safetensors", "numpy", "pillow", "pandas", "matplotlib", "tqdm"]

PROMPTS = [
    "Acrylic palette knife painting of a flower",
    "A photograph of a red fox sitting in fresh snow",
    "An isometric illustration of a lighthouse on a rocky island at sunset",
    "A close-up photo of a ceramic teapot on a wooden table",
]
SEEDS = [42, 7, 1234]
GUIDANCE = [0.0, 1.0, 2.0, 4.0, 7.5, 12.0, 20.0, 30.0]
GUIDANCE_DDIM = [0.0, 2.0, 7.5, 12.0]
STEPS_MAIN = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 50]
STEPS_LOW = [1, 2, 3, 4, 5, 8, 10]
SIZE = 512

SMOKE = {
    "prompts": PROMPTS[:2], "seeds": [42], "guidance": [0.0, 7.5], "guidance_ddim": [7.5],
    "steps_main": [1, 2, 3, 50], "steps_low": [1, 2, 3], "size": 64,
}


def arms(cfg):
    """Arm letter -> (name, scheduler, spacing, steps, guidance). E is the decoded noise."""
    return {
        "E": ("noise", None, None, [0], [0.0]),
        "A": ("pndm-leading", "pndm", "leading", cfg["steps_main"], cfg["guidance"]),
        "B": ("pndm-trailing", "pndm", "trailing", cfg["steps_low"], cfg["guidance"]),
        "C": ("ddim-leading", "ddim", "leading", cfg["steps_low"], cfg["guidance_ddim"]),
        "D": ("ddim-trailing", "ddim", "trailing", cfg["steps_low"], cfg["guidance_ddim"]),
    }


def plan_units(cfg, arm_letters):
    """All units in run order: E, then the chosen arms; within an arm by prompt, seed, guidance, steps."""
    table = arms(cfg)
    units = []
    for seed in cfg["seeds"]:
        units.append({"id": f"noise_s{seed}", "arm": "noise", "scheduler": None, "spacing": None,
                      "prompt_index": None, "prompt": None, "seed": seed, "guidance": None, "steps": 0})
    for letter in "ABCD":
        if letter not in arm_letters:
            continue
        name, scheduler, spacing, steps_list, guidance_list = table[letter]
        for p, prompt in enumerate(cfg["prompts"]):
            for seed in cfg["seeds"]:
                for g in guidance_list:
                    for n in steps_list:
                        units.append({
                            "id": f"{name}_p{p}_s{seed}_g{g:04.1f}_n{n:03d}", "arm": name,
                            "scheduler": scheduler, "spacing": spacing, "prompt_index": p,
                            "prompt": prompt, "seed": seed, "guidance": g, "steps": n,
                        })
    return units


# ---------------------------------------------------------------- files

def unit_paths(out, uid):
    return (os.path.join(out, "images", uid + ".png"), os.path.join(out, "latents", uid + ".npy"),
            os.path.join(out, "units", uid + ".json"))


def write_json_atomic(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".partial", "w") as f:
        json.dump(obj, f, indent=2, default=str)
    os.replace(path + ".partial", path)


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def unit_done(out, uid):
    """The unit's record if its JSON exists and its image and latent are there at their sizes."""
    rec = read_json(unit_paths(out, uid)[2])
    if not rec or "files" not in rec:
        return None
    for rel, size in rec["files"].items():
        path = os.path.join(out, rel)
        if not os.path.isfile(path) or os.path.getsize(path) != size:
            return None
    return rec


def clean_partials(out):
    for sub in ("images", "latents", "units", "env"):
        folder = os.path.join(out, sub)
        if os.path.isdir(folder):
            for name in os.listdir(folder):
                if name.endswith(".partial"):
                    os.remove(os.path.join(folder, name))


# ---------------------------------------------------------------- environment

def package_versions():
    found = {}
    for name in PACKAGES:
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = None
    return found


def gpu_info():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=60)
        name, driver, memory = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
        return {"name": name, "driver": driver, "memory": memory}
    except (FileNotFoundError, subprocess.TimeoutExpired, IndexError, ValueError):
        return None


def environment(args, cfg, model_dir):
    return {
        "started": datetime.datetime.now().isoformat(timespec="seconds"),
        "argv": sys.argv,
        "smoke": args.smoke,
        "device": args.device,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "gpu": gpu_info() if args.device == "cuda" else None,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "versions": package_versions(),
        "model_id": None if args.smoke else MODEL_ID,
        "model_revision": None if args.smoke else MODEL_REVISION,
        "model_variant": "fp16",
        "model_files": {rel: os.path.getsize(os.path.join(model_dir, rel))
                        for rel in MODEL_FILES if os.path.exists(os.path.join(model_dir, rel))},
        "dtype": "float16" if args.device == "cuda" else "float32",
        "seeds": cfg["seeds"],
        "prompts": cfg["prompts"],
        "size": cfg["size"],
    }


# ---------------------------------------------------------------- model

def fetch_model():
    """Download exactly MODEL_FILES at the pinned revision into the Hugging Face cache."""
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=MODEL_FILES)


def load_pipeline(model_dir, device):
    """SD 1.5 from its fp16 variant files: float16 on CUDA, float32 elsewhere; no safety checker."""
    from diffusers import StableDiffusionPipeline

    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(
        model_dir, variant="fp16", torch_dtype=dtype, safety_checker=None,
        feature_extractor=None, requires_safety_checker=False,
    )
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def make_scheduler(pipe, kind, spacing):
    """PNDM or DDIM from the model's scheduler config, changing only the timestep spacing."""
    from diffusers import DDIMScheduler, PNDMScheduler

    cls = {"pndm": PNDMScheduler, "ddim": DDIMScheduler}[kind]
    return cls.from_config(pipe.scheduler.config, timestep_spacing=spacing)


def denoise(pipe, scheduler, text_embeddings, base_latent, steps, guidance, device):
    """The loop of sd_experiment.run_single_case without the intermediate saves."""
    scheduler.set_timesteps(steps, device=device)
    latents = base_latent.clone().to(device, dtype=pipe.unet.dtype) * scheduler.init_noise_sigma
    for t in scheduler.timesteps:
        latent_input = torch.cat([latents] * 2)
        latent_input = scheduler.scale_model_input(latent_input, t)
        with torch.inference_mode():
            noise_pred = pipe.unet(latent_input, t, encoder_hidden_states=text_embeddings).sample
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + guidance * (noise_pred_text - noise_pred_uncond)
        latents = scheduler.step(noise_pred, t, latents).prev_sample
    return latents, [int(t) for t in scheduler.timesteps]


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def run_unit(out, pipe, schedulers, embeddings, base_latents, u, device, session):
    t0 = time.time()
    if u["arm"] == "noise":
        latents = base_latents[u["seed"]].clone().to(device, dtype=pipe.unet.dtype)
        timesteps = []
    else:
        scheduler = schedulers[(u["scheduler"], u["spacing"])]
        latents, timesteps = denoise(pipe, scheduler, embeddings[u["prompt_index"]],
                                     base_latents[u["seed"]], u["steps"], u["guidance"], device)
    sync(device)
    unet_seconds = time.time() - t0
    image = decode_latents(pipe, latents, device)[0].cpu()
    sync(device)
    metrics = compute_image_metrics(image, u["steps"], u["guidance"], time.time() - t0)

    img_path, lat_path, json_path = unit_paths(out, u["id"])
    os.makedirs(os.path.dirname(img_path), exist_ok=True)
    os.makedirs(os.path.dirname(lat_path), exist_ok=True)
    pixels = (image.float().clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    Image.fromarray(pixels).save(img_path + ".partial", format="PNG")
    os.replace(img_path + ".partial", img_path)
    with open(lat_path + ".partial", "wb") as f:
        np.save(f, latents[0].detach().to("cpu", torch.float16).numpy())
    os.replace(lat_path + ".partial", lat_path)
    rec = dict(u)
    rec.update({
        "timesteps": timesteps,
        "unet_passes": len(timesteps),
        "unet_seconds": round(unet_seconds, 4),
        "seconds": round(time.time() - t0, 4),
        "metrics": metrics,
        "files": {os.path.relpath(p, out): os.path.getsize(p) for p in (img_path, lat_path)},
        "session": session,
        "finished": datetime.datetime.now().isoformat(timespec="seconds"),
    })
    write_json_atomic(json_path, rec)
    return rec


# ---------------------------------------------------------------- main

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, help="results folder")
    ap.add_argument("--device", default="cuda", choices=["cuda", "mps", "cpu"])
    ap.add_argument("--smoke", action="store_true",
                    help="miniature random model and grid; no downloads; under 2 minutes on CPU")
    ap.add_argument("--arms", default="A,B,C,D", help="arms to run besides E (default A,B,C,D)")
    ap.add_argument("--max-units", type=int, default=None,
                    help="stop after this many new units (the rest run on the next start)")
    return ap.parse_args(argv)


def session_seconds(env, records):
    """From a session's start to its last finished unit (a stopped session writes no end time)."""
    start = datetime.datetime.fromisoformat(env["started"])
    ends = [datetime.datetime.fromisoformat(r["finished"]) for r in records
            if r.get("session") == env["session"]]
    return (max(ends) - start).total_seconds() if ends else env.get("seconds_this_session", 0)


def main(argv=None):
    args = parse_args(argv)
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    if args.device == "cpu":
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(0)
    np.random.seed(0)

    cfg = dict(SMOKE) if args.smoke else {
        "prompts": PROMPTS, "seeds": SEEDS, "guidance": GUIDANCE, "guidance_ddim": GUIDANCE_DDIM,
        "steps_main": STEPS_MAIN, "steps_low": STEPS_LOW, "size": SIZE,
    }
    arm_letters = {a.strip().upper() for a in args.arms.split(",") if a.strip()}
    units = plan_units(cfg, arm_letters)
    clean_partials(out)
    done = {u["id"] for u in units if unit_done(out, u["id"])}
    print(f"{len(done)} of {len(units)} units already done.", flush=True)

    session_start = time.time()
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    env_path = os.path.join(out, "env", f"session_{stamp}.json")
    new_units = 0
    if len(done) < len(units):
        if args.smoke:
            from tiny_pipeline import save_tiny_model

            model_dir = os.path.join(out, "_smoke_model")
            if not os.path.exists(os.path.join(model_dir, "model_index.json")):
                save_tiny_model(model_dir)
        else:
            model_dir = fetch_model()
        env = environment(args, cfg, model_dir)
        env["session"] = stamp
        env["started"] = datetime.datetime.fromtimestamp(session_start).isoformat(timespec="seconds")
        write_json_atomic(env_path, env)
        pipe = load_pipeline(model_dir, args.device)
        schedulers = {(k, s): make_scheduler(pipe, k, s)
                      for k in ("pndm", "ddim") for s in ("leading", "trailing")}
        embeddings = {p: prepare_text_embeddings(pipe, prompt, args.device)
                      for p, prompt in enumerate(cfg["prompts"])}
        base_latents = {s: generate_base_latent(pipe, cfg["size"], cfg["size"], s, args.device)
                        for s in cfg["seeds"]}
        for k, u in enumerate(units, 1):
            if u["id"] in done:
                continue
            if args.max_units is not None and new_units >= args.max_units:
                print(f"Stopped after {new_units} new units (--max-units); run again to continue.")
                break
            rec = run_unit(out, pipe, schedulers, embeddings, base_latents, u, args.device, stamp)
            done.add(u["id"])
            new_units += 1
            print(f"[{k}/{len(units)}] {u['id']} {rec['seconds']:.2f}s", flush=True)
        env["units_this_session"] = new_units
        env["seconds_this_session"] = round(time.time() - session_start, 1)
        env["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
        write_json_atomic(env_path, env)

    records = [unit_done(out, u["id"]) for u in units]
    if any(r is None for r in records):
        print(f"{sum(r is None for r in records)} units left.")
        return 0
    sessions = [read_json(os.path.join(out, "env", n))
                for n in sorted(os.listdir(os.path.join(out, "env"))) if n.endswith(".json")]
    passes = sum(r["unet_passes"] for r in records)
    unet_seconds = sum(r["unet_seconds"] for r in records if r["unet_passes"])
    by_arm = {}
    for r in records:
        by_arm[r["arm"]] = by_arm.get(r["arm"], 0) + 1
    write_json_atomic(os.path.join(out, "DONE.json"), {
        "units": by_arm,
        "units_total": len(records),
        "wall_seconds": round(sum(session_seconds(s, records) for s in sessions if s), 1),
        "unit_seconds": round(sum(r["seconds"] for r in records), 1),
        "unet_passes": passes,
        "seconds_per_unet_pass": round(unet_seconds / passes, 4) if passes else None,
        "sessions": sessions,
        "finished": datetime.datetime.now().isoformat(timespec="seconds"),
    })
    print(f"All {len(records)} units done; DONE.json written.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
