"""
Skip-connection study: train and score four UNet variants, three seeds each, against the saved models.

Variants, each trained with seeds 42, 43, and 44:
  unet_skip              GA8D's BasicUNet, with its additive skip connections
  unet_noskip            BasicUNetNoSkip, retrained here so it differs from
                         unet_skip only in the skips
  unet_noskip_latent2    BasicUNetNoSkip with a 2-value linear bottleneck
  unet_noskip_latent16   the same with 16 values

Units, each resumable (a unit is finished when its result.json exists):
  reference              score the saved models in hw8_results_20260210_202355
                         (autoencoder, VAE decoded from its mean, skip-free UNet);
                         a full run needs all three files (the autoencoder's
                         and the VAE's are attached to the repository's
                         release; see the README), and --smoke skips this
                         unit when any is missing
  <variant>_seed<seed>   one training run and its scoring; 12 in all, ordered
                         seed by seed so a partial job holds complete seeds

Training is the notebook's train_unet (kamp_hw8_colab.ipynb cell 15): the input
is x(1 - a) + u a with a ~ U(0, 1) per image and u ~ U(0, 1) per pixel, the loss
is the MSE against the clean image, Adam at lr 1e-4, batch 64 (shuffled, last
partial batch dropped, 937 batches per epoch), 20 epochs. Within a seed the
variants share their random numbers: each model is created right after
torch.manual_seed(seed), so unet_skip and unet_noskip start from the same
weights and the bottleneck variants from the same convolution weights, and
every epoch reseeds the shuffle and the noise from (seed, epoch), so all
variants see the same batches and noise. A run resumed from its per-epoch
checkpoint continues exactly as an uninterrupted run on the same device would.

Scoring uses all 10,000 MNIST test images with clean input and with 30% noise
(x * 0.7 + u * 0.3; u drawn on the CPU from a fixed seed, so every model sees
the same noisy images). Metrics per image, then mean and population SD: the
notebook's MSE, PSNR, and single-window SSIM, plus standard SSIM (Wang et al.
2004: 11 x 11 Gaussian window, sigma 1.5) and the PSNR of the mean MSE. Also:
copy tests (output against input for transformed digits and random rectangles)
and GA8F's 5-step generator from fixed uniform noise.

Data: MNIST from the Hugging Face dataset ylecun/mnist (the notebook's
load_dataset("mnist")), the two parquet files at a pinned revision, decoded
with PIL and passed through the notebook's Resize((32, 32)) and ToTensor.

Usage:
  python unet_skip_study.py --out RESULTS_DIR --device cuda
  python unet_skip_study.py --out SMOKE_DIR --device cpu --smoke
"""

import argparse
import hashlib
import io
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torchvision import transforms
from torchvision.utils import make_grid, save_image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from models import AutoEncoder, VAE, BasicUNet, BasicUNetNoSkip, UNetNoSkipLatent  # noqa: E402

REPO_ROOT = HERE.parent.parent
SAVED_RUN = REPO_ROOT / "hw8_experiments" / "hw8_results_20260210_202355"
SAVED_MODELS = ("AutoEncoder", "VAE", "UNet_NoSkip")
# AutoEncoder.pt and VAE.pt (68 MB each) are not in the repository; they are attached to its release.
RELEASES_URL = "https://github.com/ryanjosephkamp/generative-ai-studies/releases"

MNIST_REPO = "ylecun/mnist"
MNIST_REVISION = "77f3279092a1c1579b2250db8eafed0ad422088c"
MNIST_FILES = {
    # split: (path in the dataset repo, size in bytes, sha256)
    "train": ("mnist/train-00000-of-00001.parquet", 15561616,
              "f2c01285a9f89399335b00ee4e8d499dc4e46db5e39c74903ce5618d895eb3bf"),
    "test": ("mnist/test-00000-of-00001.parquet", 2595890,
             "d49fcf556ce25b002b302e318ce4a11098bbfe5d4499c3f35d7c72297c52374b"),
}

# The notebook's CONFIG (cell 11) and training settings (cell 15).
CONFIG = {"image_size": 32, "batch_size": 64, "epochs": 20, "lr": 1e-4, "seed": 42}
SEEDS = (42, 43, 44)      # training seeds for every variant; 42 is the notebook's
EVAL_NOISE = 0.3          # the notebook's test-time blend
EVAL_CHUNK = 250          # images per scoring batch; also the noise-draw chunk
EVAL_NOISE_SEED = 200     # CPU generator seed for the 30% noise
COPY_TEST_N = 2000        # copy tests use the first 2,000 test images
RECT_SEED = 7             # CPU generator seed for the random rectangles
GEN_SEED = 42             # CPU generator seed for the generator's starting noise
GEN_STEPS = 5             # GA8F's n_steps
GEN_SAMPLES = 64          # samples generated per model (the figure shows the first 8)

PREPROCESS = transforms.Compose([
    transforms.Resize((CONFIG["image_size"], CONFIG["image_size"])),
    transforms.ToTensor(),
])

RUNS = [
    # variant, constructor, description
    ("unet_skip", lambda: BasicUNet(), "GA8D BasicUNet with additive skip connections"),
    ("unet_noskip", lambda: BasicUNetNoSkip(), "BasicUNetNoSkip (notebook cell 9), retrained"),
    ("unet_noskip_latent2", lambda: UNetNoSkipLatent(latent_dims=2),
     "BasicUNetNoSkip with a 2-value linear bottleneck"),
    ("unet_noskip_latent16", lambda: UNetNoSkipLatent(latent_dims=16),
     "BasicUNetNoSkip with a 16-value linear bottleneck"),
]
NARROWEST = {
    "unet_skip": "64 x 8 x 8 = 4,096 in the main path; the skips carry 32 x 32 x 32 and 64 x 16 x 16",
    "unet_noskip": "64 x 8 x 8 = 4,096",
    "unet_noskip_latent2": "2",
    "unet_noskip_latent16": "16",
    "AutoEncoder": "2",
    "VAE": "2",
    "UNet_NoSkip_saved": "64 x 8 x 8 = 4,096",
}


# ----------------------------------------------------------------------------- helpers

def log(msg):
    print(msg, flush=True)


def write_json_atomic(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


def torch_save_atomic(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def param_count(model):
    return sum(p.numel() for p in model.parameters())


# ----------------------------------------------------------------------------- data

def fetch_mnist_parquet(split):
    """Download one MNIST parquet file at the pinned revision and check its size and hash."""
    from huggingface_hub import hf_hub_download
    name, size, sha = MNIST_FILES[split]
    path = hf_hub_download(MNIST_REPO, name, repo_type="dataset", revision=MNIST_REVISION)
    if os.path.getsize(path) != size or sha256_file(path) != sha:
        raise RuntimeError(f"{path}: size or sha256 does not match {MNIST_REPO}@{MNIST_REVISION}")
    return path


def read_mnist_parquet(path):
    """Return (images [N, 1, 32, 32] float32 in [0, 1], labels [N]) from an HF MNIST parquet file.

    Each image is a PNG decoded with PIL (as the datasets library does), then
    resized to 32 x 32 and scaled by the notebook's transform.
    """
    import pyarrow.parquet as pq
    table = pq.read_table(path)
    images = table.column("image").to_pylist()
    labels = table.column("label").to_pylist()
    x = torch.stack([PREPROCESS(Image.open(io.BytesIO(d["bytes"]))) for d in images])
    return x, torch.tensor(labels, dtype=torch.int64)


def write_synthetic_parquet(path, n, rng):
    """Write n random 28 x 28 stroke images in the HF MNIST parquet schema (for --smoke)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    rows, labels = [], []
    for _ in range(n):
        img = Image.new("L", (28, 28), 0)
        draw = ImageDraw.Draw(img)
        for _ in range(int(rng.integers(1, 4))):
            pts = [tuple(int(v) for v in rng.integers(4, 24, size=2)) for _ in range(3)]
            draw.line(pts, fill=int(rng.integers(160, 256)), width=int(rng.integers(2, 4)))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        rows.append({"bytes": buf.getvalue(), "path": None})
        labels.append(int(rng.integers(0, 10)))
    image_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    table = pa.table({"image": pa.array(rows, type=image_type), "label": pa.array(labels, type=pa.int64())})
    pq.write_table(table, path)


def load_data(args):
    """Return train and test tensors and a description of where they came from."""
    if args.smoke:
        data_dir = Path(args.out) / "smoke_data"
        data_dir.mkdir(parents=True, exist_ok=True)
        paths = {s: data_dir / f"{s}.parquet" for s in ("train", "test")}
        rng = np.random.default_rng(0)
        for split, n in (("train", args.n_train), ("test", args.n_test)):
            if not paths[split].exists():
                write_synthetic_parquet(paths[split], n, rng)
        source = {"kind": "synthetic stroke images in the HF MNIST parquet schema (smoke test)",
                  "train_images": args.n_train, "test_images": args.n_test}
    else:
        paths = {s: fetch_mnist_parquet(s) for s in ("train", "test")}
        source = {"kind": "Hugging Face dataset", "repo_id": MNIST_REPO, "revision": MNIST_REVISION,
                  "files": {s: {"path": MNIST_FILES[s][0], "bytes": MNIST_FILES[s][1],
                                "sha256": MNIST_FILES[s][2]} for s in MNIST_FILES}}
    x_train, _ = read_mnist_parquet(paths["train"])
    x_test, y_test = read_mnist_parquet(paths["test"])
    source["train_shape"] = list(x_train.shape)
    source["test_shape"] = list(x_test.shape)
    return x_train, x_test, y_test, source


# ----------------------------------------------------------------------------- environment

def environment(args, device):
    import PIL
    import pyarrow
    import torchvision
    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "device": str(device),
        "versions": {"torch": torch.__version__, "torchvision": torchvision.__version__,
                     "numpy": np.__version__, "pillow": PIL.__version__, "pyarrow": pyarrow.__version__},
        "torch_cuda": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "torch_threads": torch.get_num_threads(),
        "seeds": {"training": list(SEEDS), "model_init": "torch.manual_seed(seed) before each model",
                  "per_epoch": "seed * 1000 + epoch (torch global and shuffle)",
                  "eval_noise": EVAL_NOISE_SEED, "rectangles": RECT_SEED, "generator": GEN_SEED},
        "config": CONFIG,
        "smoke": bool(args.smoke),
    }
    try:
        import huggingface_hub
        env["versions"]["huggingface_hub"] = huggingface_hub.__version__
    except ImportError:
        pass
    if device.type == "cuda":
        env["gpu"] = torch.cuda.get_device_name(device)
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                  "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
            env["nvidia_smi"] = out.stdout.strip()
        except (OSError, subprocess.SubprocessError) as e:
            env["nvidia_smi"] = f"unavailable: {e}"
    return env


# ----------------------------------------------------------------------------- training

def corrupt(x, noise, amount):
    """Corrupt images by blending with noise (notebook cell 15)."""
    amount = amount.view(-1, 1, 1, 1)
    return x * (1 - amount) + noise * amount


def write_train_csv(path, history):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("epoch,loss,epoch_time_sec\n")
        for i, (loss, t) in enumerate(zip(history["losses"], history["epoch_times"])):
            f.write(f"{i + 1},{loss!r},{t!r}\n")
    os.replace(tmp, path)


def train_unet(model, x_train, epochs, device, lr, run_dir, unit, seed, batch_size, run_config):
    """The notebook's train_unet, with a checkpoint after every epoch.

    x_train is already on `device`. Resumes from run_dir/checkpoint.pt if present
    and written under the same run_config; refuses a checkpoint from another one.
    """
    model.to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {"losses": [], "epoch_times": []}
    start_epoch = 0
    ckpt_path = run_dir / "checkpoint.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        if ckpt.get("run_config") != run_config:
            raise RuntimeError(f"{ckpt_path} was written by a different configuration "
                               f"({ckpt.get('run_config')}); use another --out folder")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        history = ckpt["history"]
        start_epoch = ckpt["epoch"]
        log(f"    {unit} resumed after epoch {start_epoch}")

    n = x_train.shape[0]
    n_batches = n // batch_size              # drop_last=True
    perm_gen = torch.Generator()
    for epoch in range(start_epoch, epochs):
        torch.manual_seed(seed * 1000 + epoch)
        perm_gen.manual_seed(seed * 1000 + epoch)
        perm = torch.randperm(n, generator=perm_gen).to(x_train.device)
        epoch_start = time.time()
        epoch_losses = []
        for b in range(n_batches):
            clean = x_train[perm[b * batch_size:(b + 1) * batch_size]]

            # Add noise
            noise = torch.rand_like(clean)
            noise_amount = torch.rand(clean.shape[0]).to(device)
            noisy = corrupt(clean, noise, noise_amount)

            # Predict clean
            pred = model(noisy)
            loss = F.mse_loss(pred, clean)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_losses.append(loss.item())

        epoch_time = time.time() - epoch_start
        history["losses"].append(float(np.mean(epoch_losses)))
        history["epoch_times"].append(epoch_time)
        torch_save_atomic({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                           "history": history, "epoch": epoch + 1, "run_config": run_config}, ckpt_path)
        write_train_csv(run_dir / "train_log.csv", history)
        log(f"    {unit} epoch {epoch + 1}/{epochs} loss {history['losses'][-1]:.6f} {epoch_time:.1f}s")

    history["total_time"] = float(sum(history["epoch_times"]))
    return history


# ----------------------------------------------------------------------------- scoring

def notebook_metrics(orig, recon):
    """Per-image MSE, PSNR, and SSIM as kamp_hw8_colab.ipynb cell 21 computes them.

    MSE: mean over pixels. PSNR: 20 log10(1 / sqrt(MSE)). SSIM: one window over
    the whole image, torch.std (N - 1) for the variances and a covariance that
    divides by N, C1 = 0.01^2, C2 = 0.03^2. Computed in float64.
    """
    b = orig.shape[0]
    o = orig.reshape(b, -1).double()
    r = recon.reshape(b, -1).double()
    mse = ((r - o) ** 2).mean(dim=1)
    psnr = 20 * torch.log10(1.0 / torch.sqrt(mse))
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mo, mr = o.mean(dim=1), r.mean(dim=1)
    so, sr = o.std(dim=1), r.std(dim=1)
    cov = ((o - mo[:, None]) * (r - mr[:, None])).mean(dim=1)
    ssim = ((2 * mo * mr + c1) * (2 * cov + c2)) / ((mo ** 2 + mr ** 2 + c1) * (so ** 2 + sr ** 2 + c2))
    return mse, psnr, ssim


def _gaussian_window(size=11, sigma=1.5):
    g = torch.arange(size, dtype=torch.float64) - size // 2
    g = torch.exp(-(g ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


_WINDOW = _gaussian_window()


def standard_ssim(orig, recon, data_range=1.0):
    """Per-image SSIM of Wang et al. (2004): 11 x 11 Gaussian window (sigma 1.5),
    K1 = 0.01, K2 = 0.03, mean over the valid region of the SSIM map."""
    x, y = orig.double(), recon.double()
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2

    def filt(t):
        return F.conv2d(t, _WINDOW)

    mx, my = filt(x), filt(y)
    sxx = filt(x * x) - mx * mx
    syy = filt(y * y) - my * my
    sxy = filt(x * y) - mx * my
    m = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
    return m.flatten(1).mean(1)


@torch.no_grad()
def run_batched(fn, inputs, device):
    """Apply fn to inputs in chunks of EVAL_CHUNK on device; return float32 CPU outputs."""
    outs = [fn(inputs[i:i + EVAL_CHUNK].to(device)).float().cpu()
            for i in range(0, inputs.shape[0], EVAL_CHUNK)]
    return torch.cat(outs)


def summarize(target, output):
    mse, psnr, ssim_nb = notebook_metrics(target, output)
    ssim_std = standard_ssim(target, output)
    mean_mse = float(mse.mean())
    return {
        "mse_mean": mean_mse, "mse_sd": float(mse.std(correction=0)),
        "psnr_mean": float(psnr.mean()), "psnr_sd": float(psnr.std(correction=0)),
        "ssim_notebook_mean": float(ssim_nb.mean()), "ssim_notebook_sd": float(ssim_nb.std(correction=0)),
        "ssim_standard_mean": float(ssim_std.mean()), "ssim_standard_sd": float(ssim_std.std(correction=0)),
        "psnr_of_mean_mse": 10 * math.log10(1.0 / mean_mse) if mean_mse > 0 else float("inf"),
        "n_images": int(target.shape[0]),
    }


def make_noisy(x):
    """x * 0.7 + u * 0.3 with u drawn on the CPU in chunks of 250 from seed 200."""
    g = torch.Generator().manual_seed(EVAL_NOISE_SEED)
    return torch.cat([x[i:i + EVAL_CHUNK] * (1 - EVAL_NOISE)
                      + torch.rand(x[i:i + EVAL_CHUNK].shape, generator=g) * EVAL_NOISE
                      for i in range(0, x.shape[0], EVAL_CHUNK)])


def copy_test_inputs(x_test):
    """Copy-test inputs: the first test digits rotated, flipped, inverted, and shifted,
    and images of three random white rectangles on black."""
    m = min(COPY_TEST_N, x_test.shape[0])
    base = x_test[:m]
    g = torch.Generator().manual_seed(RECT_SEED)
    rects = torch.zeros(m, 1, 32, 32)
    for i in range(m):
        for _ in range(3):
            r0, c0 = torch.randint(0, 24, (2,), generator=g).tolist()
            h, w = torch.randint(3, 9, (2,), generator=g).tolist()
            rects[i, 0, r0:r0 + h, c0:c0 + w] = 1.0
    shifted = torch.zeros_like(base)
    shifted[:, :, 6:, 6:] = base[:, :, :-6, :-6]
    return {
        "digits (in distribution)": base,
        "rotated 90 degrees": torch.rot90(base, 1, (2, 3)),
        "flipped left-right": torch.flip(base, (3,)),
        "inverted (1 - x)": 1 - base,
        "shifted 6 px down-right": shifted,
        "random rectangles": rects,
    }


def copy_tests(fn, inputs, device):
    """MSE between the model's output and its own (noise-free) input."""
    res = {}
    for tag, inp in inputs.items():
        out = run_batched(fn, inp, device)
        res[tag] = float(((out.double() - inp.double()) ** 2).flatten(1).mean(1).mean())
    return res


@torch.no_grad()
def run_generator(model, device, run_dir):
    """GA8F's 5-step generator from fixed uniform noise; saves tensors and two PNG grids."""
    g = torch.Generator().manual_seed(GEN_SEED)
    x = torch.rand(GEN_SAMPLES, 1, 32, 32, generator=g).to(device)
    steps, preds = [x.cpu()], []
    for i in range(GEN_STEPS):
        pred = model(x)
        preds.append(pred.cpu())
        mix_factor = 1 / (GEN_STEPS - i)
        x = x * (1 - mix_factor) + pred * mix_factor
        steps.append(x.cpu())
    steps_t, preds_t = torch.stack(steps), torch.stack(preds)
    torch_save_atomic({"steps": steps_t, "preds": preds_t, "seed": GEN_SEED, "n_steps": GEN_STEPS},
                      run_dir / "generator.pt")
    # Rows: starting noise, then steps 1 to 5; columns: the first 8 samples.
    grid = steps_t[:, :8].reshape(-1, 1, 32, 32).clamp(0, 1)
    save_image(make_grid(grid, nrow=8, padding=2, pad_value=0.5), run_dir / "generator_steps.png")
    save_image(make_grid(steps_t[-1].clamp(0, 1), nrow=8, padding=2, pad_value=0.5),
               run_dir / "generator_final.png")
    final = steps_t[-1]
    return {"samples": GEN_SAMPLES, "steps": GEN_STEPS, "seed": GEN_SEED,
            "final_mean": float(final.mean()), "final_min": float(final.min()), "final_max": float(final.max()),
            "files": ["generator.pt", "generator_steps.png", "generator_final.png"]}


def score_model(fn, x_test, noisy, copy_inputs, device):
    clean_out = run_batched(fn, x_test, device)
    noisy_out = run_batched(fn, noisy, device)
    return {
        "clean": summarize(x_test, clean_out),
        "noisy30": summarize(x_test, noisy_out),
        "copy_tests": copy_tests(fn, copy_inputs, device),
    }


# ----------------------------------------------------------------------------- units

def unit_reference(unit_dir, x_test, noisy, copy_inputs, device):
    """Score the three saved models with the same inputs and metrics as the new runs."""
    models_dir = SAVED_RUN / "models"
    ae, vae, unet = AutoEncoder(), VAE(), BasicUNetNoSkip()
    files = {}
    for model, name in zip((ae, vae, unet), SAVED_MODELS):
        path = models_dir / f"{name}.pt"
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        model.to(device).eval()
        files[name] = {"path": str(path.relative_to(REPO_ROOT)), "sha256": sha256_file(path)}
    res = {"unit": "reference", "saved_model_files": files, "models": {}}
    for label, model, fn in (
        ("AutoEncoder", ae, ae),
        ("VAE", vae, lambda b: vae.decode(vae.encode(b)[0])),      # decoded from the mean
        ("UNet_NoSkip_saved", unet, unet),
    ):
        entry = {"params": param_count(model), "narrowest_layer": NARROWEST[label]}
        entry.update(score_model(fn, x_test, noisy, copy_inputs, device))
        if label == "VAE":
            entry["note"] = "decoded from the mean of q(z|x), not a sample"
        res["models"][label] = entry
    res["models"]["UNet_NoSkip_saved"]["generator"] = run_generator(unet, device, unit_dir)
    return res


def unit_run(unit, variant, seed, make_model, description, unit_dir, x_train_dev, x_test, noisy,
             copy_inputs, device, epochs, run_config):
    torch.manual_seed(seed)
    model = make_model()
    model_path = unit_dir / "model.pt"
    history = train_unet(model, x_train_dev, epochs, device, CONFIG["lr"], unit_dir, unit,
                         seed, CONFIG["batch_size"], run_config)
    torch_save_atomic(model.state_dict(), model_path)
    model.eval()
    res = {"unit": unit, "variant": variant, "seed": seed, "description": description,
           "model_class": type(model).__name__,
           "params": param_count(model), "narrowest_layer": NARROWEST[variant],
           "train": {"epochs": epochs, "batches_per_epoch": x_train_dev.shape[0] // CONFIG["batch_size"],
                     "optimizer": "Adam", "lr": CONFIG["lr"], "batch_size": CONFIG["batch_size"],
                     "final_loss": history["losses"][-1], "losses": history["losses"],
                     "epoch_times": history["epoch_times"], "total_time": history["total_time"]},
           "model_file": "model.pt", "model_sha256": sha256_file(model_path)}
    res.update(score_model(model, x_test, noisy, copy_inputs, device))
    res["generator"] = run_generator(model, device, unit_dir)
    return res


# ----------------------------------------------------------------------------- summary

SUMMARY_METRICS = ["mse_mean", "mse_sd", "psnr_mean", "psnr_of_mean_mse", "ssim_notebook_mean",
                   "ssim_standard_mean"]


def unit_name(variant, seed):
    return f"{variant}_seed{seed}"


def flat_scores(m):
    """One flat dict of a model's scores: <input>_<metric>, copy_<test>, and the final loss."""
    d = {f"{inp}_{k}": m[inp][k] for inp in ("clean", "noisy30") for k in SUMMARY_METRICS}
    d.update({f"copy_{t}": v for t, v in m["copy_tests"].items()})
    if "train" in m:
        d["final_train_loss"] = m["train"]["final_loss"]
    return d


def write_summary(out, results):
    """summary.csv (one row per model and seed, plus each variant's mean, min, and max over
    its seeds), summary.json (the same, nested), and summary.md (readable tables)."""
    rows = []                                   # (model, seed label, params, flat scores)
    ref = results.get("reference")
    if ref:
        for label, m in ref["models"].items():
            rows.append((label, "saved", m["params"], flat_scores(m)))
    agg = {}
    for variant, _, _ in RUNS:
        per_seed = [(s, results[unit_name(variant, s)]) for s in SEEDS if unit_name(variant, s) in results]
        if not per_seed:
            continue
        flats = [(s, flat_scores(r)) for s, r in per_seed]
        params = per_seed[0][1]["params"]
        for s, f in flats:
            rows.append((variant, str(s), params, f))
        keys = list(flats[0][1].keys())
        vals = {k: np.array([f[k] for _, f in flats], dtype=np.float64) for k in keys}
        stat = {"mean": {k: float(v.mean()) for k, v in vals.items()},
                "min": {k: float(v.min()) for k, v in vals.items()},
                "max": {k: float(v.max()) for k, v in vals.items()}}
        agg[variant] = {"seeds": [s for s, _ in flats], "params": params, **stat}
        for name in ("mean", "min", "max"):
            rows.append((variant, name, params, stat[name]))

    keys = []
    for _, _, _, f in rows:
        keys += [k for k in f if k not in keys]
    lines = ["model,seed,params," + ",".join(keys)]
    for model, seed, params, f in rows:
        lines.append(f"{model},{seed},{params}," + ",".join(repr(float(f.get(k, float('nan')))) for k in keys))
    (out / "summary.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(out / "summary.json", "w", encoding="utf-8") as fh:
        json.dump({"variants": agg,
                   "reference": {k: flat_scores(m) for k, m in (ref["models"].items() if ref else [])}},
                  fh, indent=1)

    md = ["Saved models (reference unit):", "",
          "| Model | Parameters | Input | MSE | PSNR, mean of per-image (dB) | PSNR of mean MSE (dB) "
          "| SSIM, notebook | SSIM, standard |", "|---|---|---|---|---|---|---|---|"]
    if ref:
        for label, m in ref["models"].items():
            for inp in ("clean", "noisy30"):
                s = m[inp]
                md.append(f"| {label} | {m['params']:,} | {'clean' if inp == 'clean' else '30% noise'} | "
                          f"{s['mse_mean']:.6f} ± {s['mse_sd']:.6f} | {s['psnr_mean']:.2f} | "
                          f"{s['psnr_of_mean_mse']:.2f} | {s['ssim_notebook_mean']:.4f} | "
                          f"{s['ssim_standard_mean']:.4f} |")
    md += ["", "Trained variants, per seed, with the mean and range (min to max) over seeds:", "",
           "| Variant | Seed | Clean MSE | 30% noise MSE | Clean PSNR of mean MSE (dB) | Clean SSIM, standard "
           "| Final training loss |", "|---|---|---|---|---|---|---|"]
    cols = ["clean_mse_mean", "noisy30_mse_mean", "clean_psnr_of_mean_mse", "clean_ssim_standard_mean",
            "final_train_loss"]
    fmt = {"clean_mse_mean": ".6f", "noisy30_mse_mean": ".6f", "clean_psnr_of_mean_mse": ".2f",
           "clean_ssim_standard_mean": ".4f", "final_train_loss": ".6f"}
    for variant, a in agg.items():
        for s in a["seeds"]:
            f = flat_scores(results[unit_name(variant, s)])
            md.append(f"| {variant} | {s} | " + " | ".join(format(f[c], fmt[c]) for c in cols) + " |")
        md.append(f"| {variant} | mean | " + " | ".join(format(a["mean"][c], fmt[c]) for c in cols) + " |")
        md.append(f"| {variant} | range | " + " | ".join(
            f"{format(a['min'][c], fmt[c])} to {format(a['max'][c], fmt[c])}" for c in cols) + " |")
    tags = [k[len("copy_"):] for k in keys if k.startswith("copy_")]
    md += ["", "Copy tests (MSE between output and its own noise-free input; trained variants are the "
           "mean over seeds, with the range below):", "",
           "| Model | " + " | ".join(tags) + " |", "|---" * (len(tags) + 1) + "|"]
    if ref:
        for label, m in ref["models"].items():
            md.append(f"| {label} | " + " | ".join(f"{m['copy_tests'][t]:.5f}" for t in tags) + " |")
    for variant, a in agg.items():
        md.append(f"| {variant}, mean | " + " | ".join(f"{a['mean']['copy_' + t]:.5f}" for t in tags) + " |")
        md.append(f"| {variant}, range | " + " | ".join(
            f"{a['min']['copy_' + t]:.5f} to {a['max']['copy_' + t]:.5f}" for t in tags) + " |")
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="results folder")
    ap.add_argument("--device", default="cuda", choices=["cuda", "mps", "cpu"])
    ap.add_argument("--smoke", action="store_true",
                    help="tiny run on synthetic data: 2 epochs, 128 training and 64 test images, no downloads")
    ap.add_argument("--threads", type=int, default=2, help="CPU threads when --device is cpu or mps")
    args = ap.parse_args()

    missing = [f"{name}.pt" for name in SAVED_MODELS if not (SAVED_RUN / "models" / f"{name}.pt").exists()]
    if missing and not args.smoke:
        sys.exit(f"missing saved models in {SAVED_RUN / 'models'}: {', '.join(missing)}. "
                 "The reference unit scores all three; --smoke runs without them. "
                 f"AutoEncoder.pt and VAE.pt are attached to the repository's release: {RELEASES_URL}")

    t_start = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if args.device != "cuda":
        torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    epochs = CONFIG["epochs"]
    args.n_train, args.n_test = 128, 64
    if args.smoke:
        epochs = 2

    t0 = time.time()
    x_train, x_test, _, data_source = load_data(args)
    noisy = make_noisy(x_test)
    copy_inputs = copy_test_inputs(x_test)
    env = environment(args, device)
    env["data"] = data_source
    env["data_load_seconds"] = time.time() - t0
    env["epochs_run"] = epochs
    env["started"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    write_json_atomic(out / "env.json", env)
    # One line per start, so a job resumed on another machine keeps both environments.
    with open(out / "env_history.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(env) + "\n")
    log(f"data: train {tuple(x_train.shape)}, test {tuple(x_test.shape)} ({env['data_load_seconds']:.1f}s); "
        f"device {device}{' ' + env['gpu'] if 'gpu' in env else ''}")

    # Units: the reference scoring, then every variant for seed 42, then 43, then 44.
    plan = [("reference", None, None)] + [(unit_name(v, s), v, s) for s in SEEDS for v, _, _ in RUNS]
    if missing:
        plan = plan[1:]
        log(f"smoke: skipping the reference unit; missing {', '.join(missing)}")
    units = [u for u, _, _ in plan]
    data_id = {"kind": data_source["kind"], "revision": data_source.get("revision"),
               "train_shape": data_source["train_shape"], "test_shape": data_source["test_shape"]}
    results = {}
    x_train_dev = None
    done_count = 0
    for k, (unit, variant, seed) in enumerate(plan, 1):
        unit_dir = out / "units" / unit
        unit_dir.mkdir(parents=True, exist_ok=True)
        result_path = unit_dir / "result.json"
        run_config = {"smoke": bool(args.smoke), "data": data_id}
        if variant is not None:
            run_config.update({"variant": variant, "seed": seed, "epochs": epochs})
        if result_path.exists():
            done = json.loads(result_path.read_text(encoding="utf-8"))
            if done.get("run_config") != run_config:
                raise RuntimeError(f"{result_path} was written by a different configuration "
                                   f"({done.get('run_config')}); use another --out folder")
            results[unit] = done
            log(f"[{k}/{len(units)}] {unit} skipped (already done)")
            done_count += 1
            continue
        t_unit = time.time()
        if unit == "reference":
            res = unit_reference(unit_dir, x_test, noisy, copy_inputs, device)
        else:
            if x_train_dev is None:
                x_train_dev = x_train.to(device)
            _, make_model, description = next(r for r in RUNS if r[0] == variant)
            res = unit_run(unit, variant, seed, make_model, description, unit_dir, x_train_dev, x_test,
                           noisy, copy_inputs, device, epochs, run_config)
        res["run_config"] = run_config
        res["unit_seconds"] = time.time() - t_unit
        write_json_atomic(result_path, res)
        ckpt = unit_dir / "checkpoint.pt"
        if ckpt.exists():
            ckpt.unlink()
        results[unit] = res
        done_count += 1
        log(f"[{k}/{len(units)}] {unit} {res['unit_seconds']:.1f}s")

    write_summary(out, results)
    write_json_atomic(out / "DONE.json", {
        "units_total": len(units), "units_done": done_count, "units": units,
        "wall_seconds_this_start": time.time() - t_start,
        "unit_seconds": {u: results[u].get("unit_seconds") for u in units},
        "training_seconds": {u: results[u]["train"]["total_time"] for u in units if "train" in results[u]},
        "starts": sum(1 for _ in open(out / "env_history.jsonl", encoding="utf-8")),
        "versions": env["versions"], "torch_cuda": env["torch_cuda"], "gpu": env.get("gpu"),
        "smoke": bool(args.smoke),
    })
    log(f"done: {done_count}/{len(units)} units; summary in {out / 'summary.md'}")


if __name__ == "__main__":
    main()
