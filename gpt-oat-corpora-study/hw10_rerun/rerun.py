# Author: Ryan Kamp
# Course: CS6078 Generative AI
# Assignment: Assignment 10 – GPT from Scratch
# rerun.py

"""Held-out rerun of the parametric study.

Trains the original model (hw10_scripts/gpt_model.py, unchanged) with the original recipe
(Adam, constant learning rate, fp32, no warmup) on the first 90% of each text's tokens and
scores it on the last 10% two ways: over windows of the model's own context length (native),
and on the same tokens from exactly the previous 32 tokens for every model (fixed context). One unit is one training run of one configuration on one text with
one seed; 21 runs per (text, seed) cover the design's 25 configurations (see design.py).

Each unit's results go to units/<text>/seed<k>/<run>.json, written under a temporary name and
renamed into place when the run is complete; finished units are skipped on the next start. Runs
save a checkpoint every --ckpt-seconds and resume from it, so the job can be stopped and started
again at any point. DONE.json is written once every unit is finished.

Usage:
    python hw10_rerun/rerun.py --out DIR [--device cuda|mps|cpu] [--smoke]
                               [--tokenizer-dir DIR] [--seeds 0,1,2] [--texts a,b]
"""

import os
import sys

# cuBLAS needs this set before CUDA starts for deterministic matrix products.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import hashlib
import json
import math
import platform
import re
import shutil
import subprocess
import tempfile
import time
import warnings
from datetime import datetime, timezone

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "hw10_scripts"))

import design as D  # noqa: E402
from gpt_model import GPT, GPTConfig, compute_text_metrics  # noqa: E402

# tiktoken's GPT-2 BPE files: the URL tiktoken loads each from, and its SHA-256.
GPT2_FILES = {
    "vocab.bpe": ("https://openaipublic.blob.core.windows.net/gpt-2/encodings/main/vocab.bpe",
                  "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5"),
    "encoder.json": ("https://openaipublic.blob.core.windows.net/gpt-2/encodings/main/encoder.json",
                     "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783"),
}

EVAL_CHUNK_TOKENS = 4096   # tokens per forward pass when scoring
FIXED_CHUNK_WINDOWS = 2048 # fixed-context windows per forward pass

# Warnings raised during the session (for example, deterministic-algorithm notices), kept for
# the results.
SESSION_WARNINGS = []
_show_warning = warnings.showwarning


def _record_warning(message, category, filename, lineno, file=None, line=None):
    SESSION_WARNINGS.append(f"{category.__name__}: {message}")
    _show_warning(message, category, filename, lineno, file, line)


warnings.showwarning = _record_warning


# ── Files ───────────────────────────────────────────────────────────────

def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    with open(path, "rb") as f:
        return sha256_bytes(f.read())


def write_json(path, obj):
    """Write JSON to a temporary name, then rename it into place."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def remove_stale_tmp(out_dir):
    """Delete temporary files a stopped run left behind."""
    for root, _, files in os.walk(out_dir):
        for name in files:
            if name.endswith(".tmp"):
                os.remove(os.path.join(root, name))


# ── Tokenizer and texts ─────────────────────────────────────────────────

def gpt2_encoding(tokenizer_dir, work_dir):
    """tiktoken's GPT-2 encoding.

    With tokenizer_dir, the two BPE files are read from there, checked against tiktoken's
    SHA-256 hashes, and placed in a private tiktoken cache, so nothing is downloaded. Without
    it, tiktoken uses its own cache and downloads the files if they are missing.
    """
    if tokenizer_dir:
        cache = os.path.join(work_dir, "tiktoken-cache")
        os.makedirs(cache, exist_ok=True)
        for name, (url, expected) in GPT2_FILES.items():
            with open(os.path.join(tokenizer_dir, name), "rb") as f:
                data = f.read()
            if sha256_bytes(data) != expected:
                raise SystemExit(f"{name} in {tokenizer_dir} does not match tiktoken's GPT-2 file")
            with open(os.path.join(cache, hashlib.sha1(url.encode()).hexdigest()), "wb") as f:
                f.write(data)
        os.environ["TIKTOKEN_CACHE_DIR"] = cache
    import tiktoken
    return tiktoken.get_encoding("gpt2")


def load_text(key, enc):
    """Tokenize one committed text (text mode, so CRLF reads as LF) and split it."""
    fname, expected, _ = D.TEXTS[key]
    path = os.path.join(D.TEXTS_DIR, fname)
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    ids = np.array(enc.encode_ordinary(text), dtype=np.uint16)
    if len(ids) != expected:
        raise SystemExit(f"{fname}: {len(ids):,} tokens, expected {expected:,}")
    cut = D.split_point(len(ids))
    return {
        "key": key,
        "file": fname,
        "file_sha256": sha256_file(path),
        "tokens": int(len(ids)),
        "tokens_sha256": sha256_bytes(ids.tobytes()),
        "train": ids[:cut],
        "heldout": ids[cut:],
    }


# ── Scoring sets ────────────────────────────────────────────────────────

def tile(arr, T):
    """Inputs and targets of the non-overlapping T-token windows that tile `arr`."""
    n = (len(arr) - 1) // T
    x = torch.from_numpy(arr[:n * T].astype(np.int64)).view(n, T)
    y = torch.from_numpy(arr[1:n * T + 1].astype(np.int64)).view(n, T)
    return x, y


def train_chunks(train, total):
    """Contiguous chunks spread evenly over the training part, `total` tokens together."""
    k = D.TRAIN_EVAL_CHUNKS
    length = total // k
    last = len(train) - length - 1
    starts = [round(i * last / (k - 1)) for i in range(k)]
    return [train[s:s + length + 1] for s in starts], starts, length


class ScoringSets:
    """Held-out and training-loss windows for one text, built once per context length."""

    def __init__(self, text, device, cap=None):
        self.device = device
        self.heldout = text["heldout"] if cap is None else text["heldout"][:cap + 1]
        total = min(len(self.heldout), D.TRAIN_EVAL_CAP if cap is None else min(cap, D.TRAIN_EVAL_CAP))
        self.chunks, self.chunk_starts, self.chunk_length = train_chunks(text["train"], total)
        self.train_tokens = torch.from_numpy(text["train"].astype(np.int64)).to(device)
        self._cache = {}

    def fixed(self, C):
        """Fixed-context windows: input held-out[j - C:j], target held-out[j], every j >= C."""
        key = ("fixed", C)
        if key not in self._cache:
            h = torch.from_numpy(self.heldout.astype(np.int64))
            x = h.unfold(0, C, 1)[:-1]            # row k: tokens k .. k + C - 1
            y = h[C:]                             # row k's target: token k + C
            self._cache[key] = (x.contiguous().to(self.device), y.to(self.device))
        return self._cache[key]

    def windows(self, T):
        if T not in self._cache:
            hx, hy = tile(self.heldout, T)
            parts = [tile(c, T) for c in self.chunks]
            tx = torch.cat([p[0] for p in parts])
            ty = torch.cat([p[1] for p in parts])
            self._cache[T] = tuple(t.to(self.device) for t in (hx, hy, tx, ty))
        return self._cache[T]


@torch.no_grad()
def mean_loss(model, x, y):
    """Mean cross-entropy over every position of the windows (x, y)."""
    rows = max(1, EVAL_CHUNK_TOKENS // x.size(1))
    total = 0.0
    for i in range(0, x.size(0), rows):
        yb = y[i:i + rows]
        _, loss = model(x[i:i + rows], yb)
        total += loss.item() * yb.numel()
    return total / y.numel()


@torch.no_grad()
def fixed_context_loss(model, x, y):
    """Mean cross-entropy of each window's next token, predicted from the window alone."""
    total = 0.0
    for i in range(0, x.size(0), FIXED_CHUNK_WINDOWS):
        logits, _ = model(x[i:i + FIXED_CHUNK_WINDOWS])     # no targets: last position only
        total += F.cross_entropy(logits[:, -1, :], y[i:i + FIXED_CHUNK_WINDOWS],
                                 reduction="sum").item()
    return total / y.numel()


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def sample_text(model, enc, block_size, device, seed, n_tokens):
    """One text sample from the fixed prompt, drawn with a generator seeded per run seed."""
    gen = torch.Generator().manual_seed(D.SAMPLE_SEED_OFFSET + seed)
    idx = torch.tensor([enc.encode_ordinary(D.PROMPT)], dtype=torch.long, device=device)
    for _ in range(n_tokens):
        logits, _ = model(idx[:, -block_size:])
        probs = F.softmax(logits[:, -1, :].float(), dim=-1).cpu()
        nxt = torch.multinomial(probs, 1, generator=gen)
        idx = torch.cat([idx, nxt.to(device)], dim=1)
    ids = idx[0].tolist()
    # The model's 50,304 outputs include 47 padding ids the tokenizer can't decode.
    pad = sum(1 for t in ids if t >= enc.n_vocab)
    raw = b"".join(enc.decode_single_token_bytes(t) if t < enc.n_vocab else "�".encode()
                   for t in ids)
    text = raw.decode("utf-8", errors="replace")
    metrics = compute_text_metrics(text)
    return {"text": text, "padding_ids": pad, "word_diversity": metrics["vocab_diversity"],
            "words": metrics["total_words"]}


# ── One unit ────────────────────────────────────────────────────────────

def batch_starts(n_train, B, T, seed, steps):
    """Window start offsets for every step, one randint draw per step from the run's generator.

    Every configuration with the same (batch, context) and seed sees the same batches; a
    shorter run's batches are the start of a longer run's. Offsets lie in [0, n_train - T - 1],
    so no window reaches the held-out part.
    """
    gen = torch.Generator().manual_seed(D.BATCH_SEED_OFFSET + seed)
    return torch.stack([torch.randint(n_train - T, (B,), generator=gen) for _ in range(steps)])


def score(model, sets, cfg, step, n_train, fixed_context=None):
    """Native held-out and training loss; with fixed_context, also the fixed-context score."""
    hx, hy, tx, ty = sets.windows(cfg["block_size"])
    model.eval()
    held = mean_loss(model, hx, hy)
    train = mean_loss(model, tx, ty)
    fixed = {}
    if fixed_context:
        fx, fy = sets.fixed(fixed_context)
        fixed = {"fixed_context_loss": fixed_context_loss(model, fx, fy),
                 "fixed_context_tokens": int(fy.numel())}
    model.train()
    tokens = step * cfg["batch_size"] * cfg["block_size"]
    return fixed | {
        "step": step,
        "tokens_seen": tokens,
        "passes": tokens / n_train,
        "heldout_loss": held,
        "heldout_perplexity": math.exp(held) if held < 700 else float("inf"),
        "train_loss": train,
        "gap": held - train,
        "heldout_tokens": int(hy.numel()),
        "train_tokens": int(ty.numel()),
    }


def save_checkpoint(path, model, opt, state, fingerprint):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    torch.save({"fingerprint": fingerprint, "model": model.state_dict(),
                "optimizer": opt.state_dict(), "state": state}, tmp)
    os.replace(tmp, path)


def run_unit(unit, text, seed, run, sets, enc, device, args, session, paths):
    """Train one run, scoring it at its checkpoints, resuming from a saved checkpoint if any."""
    cfg = run["config"]
    B, T, steps = cfg["batch_size"], cfg["block_size"], cfg["max_iters"]
    n_train = len(text["train"])
    fixed_ctx = D.fixed_context(args.smoke)
    fixed_steps = set(run["fixed_context_steps"])
    fingerprint = {"unit": unit, "config": cfg, "seed": seed, "smoke": args.smoke,
                   "checkpoints": list(run["checkpoints"]), "fixed_context": fixed_ctx,
                   "fixed_context_steps": sorted(fixed_steps), "tokens_sha256": text["tokens_sha256"]}

    torch.manual_seed(seed)                                  # initial weights, built on the CPU
    model = GPT(GPTConfig(**cfg, device=device)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])

    state = {"step": 0, "records": [], "samples": {}, "history": [],
             "train_seconds": 0.0, "eval_seconds": 0.0, "segments": []}
    ckpt_path = paths["checkpoint"]
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if ck["fingerprint"] == fingerprint:
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["optimizer"])
            state = ck["state"]
            print(f"    resumed {unit} from step {state['step']}", flush=True)
        else:
            print(f"    ignored a checkpoint for {unit} made with a different setup", flush=True)

    starts = batch_starts(n_train, B, T, seed, steps).to(device)
    offsets = torch.arange(T, device=device)
    tokens = sets.train_tokens
    history = torch.zeros(steps, device=device)
    if state["history"]:
        history[:len(state["history"])] = torch.tensor(state["history"], device=device)
    checkpoints = set(run["checkpoints"])
    sample_steps = {r["step"] for r in run["rows"]}
    first_step = state["step"] + 1
    segment_start = time.time()
    last_save = time.time()

    model.train()
    t0 = time.time()
    for step in range(first_step, steps + 1):
        idx = starts[step - 1][:, None] + offsets
        x, y = tokens[idx], tokens[idx + 1]
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        history[step - 1] = loss.detach()

        if step in checkpoints:
            sync(device)
            now = time.time()
            state["train_seconds"] += now - t0
            rec = score(model, sets, cfg, step, n_train,
                        fixed_ctx if step in fixed_steps else None)
            if step in sample_steps:
                state["samples"][str(step)] = sample_text(model, enc, T, device, seed, args.sample_tokens)
            sync(device)
            state["eval_seconds"] += time.time() - now
            rec["train_seconds"] = state["train_seconds"]
            state["records"].append(rec)
            state["step"] = step
            if len(run["checkpoints"]) > 4 or args.verbose:
                fixed = (f" fixed-context {rec['fixed_context_loss']:.4f}"
                         if "fixed_context_loss" in rec else "")
                print(f"    {unit} step {step}/{steps} held-out {rec['heldout_loss']:.4f}{fixed} "
                      f"train {rec['train_loss']:.4f}", flush=True)
            t0 = time.time()

        if args.ckpt_seconds >= 0 and time.time() - last_save >= args.ckpt_seconds and step < steps:
            sync(device)
            now = time.time()
            state["train_seconds"] += now - t0
            state["step"] = step
            state["history"] = history[:step].tolist()
            seg = state["segments"] + [{"session": session, "from_step": first_step, "to_step": step,
                                        "seconds": now - segment_start}]
            save_checkpoint(ckpt_path, model, opt, dict(state, segments=seg), fingerprint)
            print(f"    checkpoint {unit} step {step}", flush=True)
            last_save = t0 = time.time()

    sync(device)
    state["train_seconds"] += time.time() - t0
    state["segments"].append({"session": session, "from_step": first_step, "to_step": steps,
                              "seconds": time.time() - segment_start})
    history = history.tolist()

    result = {
        "unit": unit,
        "text": text["key"],
        "seed": seed,
        "run": run["name"],
        "smoke": args.smoke,
        "config": cfg,
        "rows": run["rows"],
        "param_count": model.count_parameters(),
        "n_train": n_train,
        "n_heldout": len(text["heldout"]),
        "fixed_context": fixed_ctx,
        "checkpoints": state["records"],
        "samples": state["samples"],
        "loss_history": [round(v, 5) for v in history],
        "train_seconds": state["train_seconds"],
        "eval_seconds": state["eval_seconds"],
        "segments": state["segments"],
        "device": device,
        "seeds": {"init": seed, "batches": D.BATCH_SEED_OFFSET + seed,
                  "samples": D.SAMPLE_SEED_OFFSET + seed},
        "warnings": sorted(set(SESSION_WARNINGS)),
    }
    write_json(paths["result"], result)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    del model, opt
    if device == "cuda":
        torch.cuda.empty_cache()
    return result


# ── Environment ─────────────────────────────────────────────────────────

def pick_device(name):
    if name == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda, but CUDA isn't available")
    if name == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("--device mps, but MPS isn't available")
    return name


def set_determinism():
    """Full fp32 and deterministic kernels (see the job notes for the TF32 choice)."""
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_float32_matmul_precision("highest")   # TF32 off for matrix products


def run_command(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def environment(device, args, texts, session, tokenizer_dir):
    import tiktoken
    import tqdm
    libs = {"torch": torch.__version__, "numpy": np.__version__,
            "tiktoken": tiktoken.__version__, "tqdm": tqdm.__version__}
    try:
        import regex
        libs["regex"] = regex.__version__
    except ImportError:
        pass
    gpu = None
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        smi = run_command(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                           "--format=csv,noheader"]) if shutil.which("nvidia-smi") else None
        header = run_command(["nvidia-smi"]) if shutil.which("nvidia-smi") else None
        m = re.search(r"CUDA Version:\s*([\d.]+)", header or "")
        gpu = {"name": torch.cuda.get_device_name(0),
               "capability": list(torch.cuda.get_device_capability(0)),
               "memory_gb": round(props.total_memory / 1e9, 1),
               "nvidia_smi": smi,
               "driver_cuda_version": m.group(1) if m else None,
               "torch_cuda_version": torch.version.cuda,
               "cudnn_version": torch.backends.cudnn.version()}
    repo = os.path.dirname(HERE)
    commit = run_command(["git", "-C", repo, "rev-parse", "HEAD"])
    dirty = run_command(["git", "-C", repo, "status", "--porcelain", "--untracked-files=no"])
    return {
        "session": session,
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "argv": sys.argv,
        "device": device,
        "gpu": gpu,
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_threads": torch.get_num_threads(),
        "libraries": libs,
        "determinism": {
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "attention_backend": "scaled_dot_product_attention, math backend only",
        },
        "seeds": {"runs": list(args.seeds), "init": "torch.manual_seed(seed)",
                  "batches": f"torch.Generator seeded {D.BATCH_SEED_OFFSET} + seed",
                  "samples": f"torch.Generator seeded {D.SAMPLE_SEED_OFFSET} + seed"},
        "git": {"commit": commit, "dirty": bool(dirty) if dirty is not None else None},
        "code_sha256": {name: sha256_file(os.path.join(d, name)) for d, name in [
            (HERE, "rerun.py"), (HERE, "design.py"),
            (os.path.join(repo, "hw10_scripts"), "gpt_model.py")]},
        "tokenizer": {"encoding": "tiktoken gpt2", "files_from": tokenizer_dir or "tiktoken cache",
                      "sha256": {k: v[1] for k, v in GPT2_FILES.items()}},
        "texts": {k: {f: t[f] for f in ("file", "file_sha256", "tokens", "tokens_sha256")}
                  | {"train_tokens": int(len(t["train"])), "heldout_tokens": int(len(t["heldout"]))}
                  for k, t in texts.items()},
        "models_downloaded": [],
    }


def design_summary(smoke):
    runs = D.training_runs(smoke)
    return {
        "smoke": smoke,
        "fixed_context": D.fixed_context(smoke),
        "texts": {k: {"file": v[0], "tokens": v[1]} for k, v in D.TEXTS.items()},
        "heldout_fraction": D.HELDOUT_FRACTION,
        "seeds": list(D.SMOKE["seeds"] if smoke else D.SEEDS),
        "configurations": D.configurations(),
        "runs_per_text_and_seed": [{k: r[k] for k in ("name", "config", "rows", "checkpoints",
                                                      "fixed_context_steps")}
                                   for r in runs],
    }


# ── Main ────────────────────────────────────────────────────────────────

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Held-out rerun of the GPT parametric study.")
    p.add_argument("--out", required=True, help="results folder")
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    p.add_argument("--smoke", action="store_true",
                   help="tiny version: 2 seeds, scaled-down configurations, under 2 minutes on 2 CPU threads")
    p.add_argument("--tokenizer-dir", default=None,
                   help="folder with GPT-2's vocab.bpe and encoder.json (no download)")
    p.add_argument("--seeds", default=None, help="comma-separated seeds (default: 0,1,2)")
    p.add_argument("--texts", default=None, help="comma-separated texts (default: all three)")
    p.add_argument("--ckpt-seconds", type=float, default=180.0,
                   help="seconds between checkpoints within a run (negative: none)")
    p.add_argument("--threads", type=int, default=2, help="CPU threads for torch")
    p.add_argument("--verbose", action="store_true", help="print every scoring step")
    args = p.parse_args(argv)
    default_seeds = D.SMOKE["seeds"] if args.smoke else D.SEEDS
    args.seeds = tuple(int(s) for s in args.seeds.split(",")) if args.seeds else tuple(default_seeds)
    args.texts = tuple(args.texts.split(",")) if args.texts else tuple(D.TEXTS)
    for t in args.texts:
        if t not in D.TEXTS:
            p.error(f"unknown text {t}; choose from {', '.join(D.TEXTS)}")
    args.sample_tokens = D.SMOKE["sample_tokens"] if args.smoke else D.SAMPLE_TOKENS
    return args


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(args.threads)
    device = pick_device(args.device)
    set_determinism()
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    remove_stale_tmp(out)
    session = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    t_session = time.time()

    summary = design_summary(args.smoke)
    design_path = os.path.join(out, "design.json")
    if os.path.exists(design_path):
        with open(design_path) as f:
            if json.load(f) != json.loads(json.dumps(summary)):
                raise SystemExit(f"{out} holds results of a different design (smoke or full); "
                                 "use another --out")
    else:
        write_json(design_path, summary)

    with tempfile.TemporaryDirectory() as work:
        enc = gpt2_encoding(args.tokenizer_dir, work)
        texts = {k: load_text(k, enc) for k in args.texts}

    env = environment(device, args, texts, session, args.tokenizer_dir)
    write_json(os.path.join(out, "env", f"session-{session}.json"), env)
    gpu = env["gpu"]["name"] if env["gpu"] else platform.processor() or platform.machine()
    print(f"session {session}: device {device} ({gpu}), torch {torch.__version__}, "
          f"{'smoke test' if args.smoke else 'full rerun'}", flush=True)

    runs = D.training_runs(args.smoke)
    units = [(seed, key, run) for seed in args.seeds for key in args.texts for run in runs]
    n = len(units)
    cap = D.SMOKE["eval_cap"] if args.smoke else None
    sets = {}
    computed = skipped = 0
    with sdpa_kernel(SDPBackend.MATH):
        for k, (seed, key, run) in enumerate(units, 1):
            unit = f"{key}/seed{seed}/{run['name']}"
            paths = {"result": os.path.join(out, "units", key, f"seed{seed}", run["name"] + ".json"),
                     "checkpoint": os.path.join(out, "checkpoints", key, f"seed{seed}",
                                                run["name"] + ".pt")}
            if os.path.exists(paths["result"]):
                if os.path.exists(paths["checkpoint"]):     # stopped between the two writes
                    os.remove(paths["checkpoint"])
                skipped += 1
                print(f"[{k}/{n}] {unit} done earlier", flush=True)
                continue
            if key not in sets:
                sets[key] = ScoringSets(texts[key], device, cap)
            t0 = time.time()
            res = run_unit(unit, texts[key], seed, run, sets[key], enc, device, args, session, paths)
            computed += 1
            last = res["checkpoints"][-1]
            print(f"[{k}/{n}] {unit} {time.time() - t0:.1f}s held-out {last['heldout_loss']:.4f} "
                  f"fixed-context {last['fixed_context_loss']:.4f}", flush=True)

    # DONE.json once every unit of the design (all texts and seeds) is finished.
    seeds_all = D.SMOKE["seeds"] if args.smoke else D.SEEDS
    expected = [os.path.join(out, "units", key, f"seed{s}", r["name"] + ".json")
                for s in seeds_all for key in D.TEXTS for r in runs]
    done = [p for p in expected if os.path.exists(p)]
    if len(done) == len(expected):
        unit_seconds = 0.0
        for p in done:
            with open(p) as f:
                r = json.load(f)
            unit_seconds += r["train_seconds"] + r["eval_seconds"]
        write_json(os.path.join(out, "DONE.json"), {
            "units": len(expected),
            "computed_this_session": computed,
            "skipped_this_session": skipped,
            "session_wall_seconds": time.time() - t_session,
            "unit_seconds_total": unit_seconds,
            "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "device": device,
            "gpu": env["gpu"],
            "libraries": env["libraries"],
            "git": env["git"],
            "warnings": sorted(set(SESSION_WARNINGS)),
        })
        print(f"all {len(expected)} units done; wrote DONE.json", flush=True)
    else:
        print(f"{len(done)} of {len(expected)} units done", flush=True)


if __name__ == "__main__":
    main()
