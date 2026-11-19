"""
Figures for the skip-connection study, drawn on the CPU from saved weights in a few seconds.

  reconstructions_saved_models.png   the first eight MNIST test digits; the saved autoencoder,
                                     VAE (decoded from its mean), and skip-free UNet on the clean
                                     digits; the same digits with 30% noise; and the skip-free
                                     UNet on those noisy digits
  reconstructions_unet_variants.png  the same clean digits through each UNet variant trained by
                                     unet_skip_study.py (one training seed), with the autoencoder
                                     for comparison
  generator_unet_variants.png        GA8F's 5-step generator for each UNet, started from the same
                                     uniform noise (seed 42): the first eight final samples

The 30% noise is the first chunk of the scoring draw in unet_skip_study.py, so the noisy row
shows inputs the scores were computed on. The generator is rerun here on the CPU from the
saved weights with the study's settings; unet_skip_study.py saves its own GPU samples as
generator_final.png in each unit folder.

Usage:
  python unet_study_figures.py [--results DIR] [--seed 42] [--test-parquet FILE] [--out DIR]

--results is a folder written by unet_skip_study.py (default: the November 11, 2026 run in
hw8_experiments/unet_skip_study_20261111). --test-parquet reads the MNIST test split from a
local parquet file in the Hugging Face schema; without it, the pinned file is downloaded and
checked as in unet_skip_study.py.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from models import AutoEncoder, VAE, BasicUNet, BasicUNetNoSkip, UNetNoSkipLatent  # noqa: E402
import unet_skip_study as study  # noqa: E402

DEFAULT_RESULTS = study.REPO_ROOT / "hw8_experiments" / "unet_skip_study_20261111"
N_SHOW = 8

VARIANTS = [
    # unit prefix, constructor, row label
    ("unet_skip", BasicUNet, "UNet with skips"),
    ("unet_noskip", BasicUNetNoSkip, "Skip-free UNet"),
    ("unet_noskip_latent16", lambda: UNetNoSkipLatent(latent_dims=16), "Skip-free, 16-value bottleneck"),
    ("unet_noskip_latent2", lambda: UNetNoSkipLatent(latent_dims=2), "Skip-free, 2-value bottleneck"),
]


def load(model, path):
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.eval()


def image_rows(rows, path, title):
    """Save a grid with one labeled row per (label, images [N, 1, 32, 32]) pair."""
    fig, axes = plt.subplots(len(rows), N_SHOW, figsize=(N_SHOW * 0.9 + 2.2, len(rows) * 0.95 + 0.4))
    for r, (label, imgs) in enumerate(rows):
        for c in range(N_SHOW):
            ax = axes[r, c]
            ax.imshow(imgs[c, 0].clamp(0, 1).numpy(), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
        axes[r, 0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def generate(model):
    """GA8F's generator with unet_skip_study.py's settings; returns the final samples."""
    g = torch.Generator().manual_seed(study.GEN_SEED)
    x = torch.rand(study.GEN_SAMPLES, 1, 32, 32, generator=g)
    for i in range(study.GEN_STEPS):
        pred = model(x)
        mix_factor = 1 / (study.GEN_STEPS - i)
        x = x * (1 - mix_factor) + pred * mix_factor
    return x


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", default=str(DEFAULT_RESULTS), help="folder written by unet_skip_study.py")
    ap.add_argument("--seed", type=int, default=42, choices=list(study.SEEDS), help="training seed to show")
    ap.add_argument("--test-parquet", default=None, help="local MNIST test parquet (Hugging Face schema)")
    ap.add_argument("--out", default=None, help="output folder (default: RESULTS/figures)")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    saved = study.SAVED_RUN / "models"
    missing = [f"{name}.pt" for name in study.SAVED_MODELS if not (saved / f"{name}.pt").exists()]
    if missing:
        sys.exit(f"missing saved models in {saved}: {', '.join(missing)}. The figures need all three. "
                 f"AutoEncoder.pt and VAE.pt are attached to the repository's release: {study.RELEASES_URL}")

    results = Path(args.results)
    out = Path(args.out) if args.out else results / "figures"
    out.mkdir(parents=True, exist_ok=True)

    test_path = args.test_parquet or study.fetch_mnist_parquet("test")
    x_test, y_test = study.read_mnist_parquet(test_path)
    x = x_test[:N_SHOW]
    noisy = study.make_noisy(x_test[:study.EVAL_CHUNK])[:N_SHOW]
    print("digits shown:", y_test[:N_SHOW].tolist())

    ae = load(AutoEncoder(), saved / "AutoEncoder.pt")
    vae = load(VAE(), saved / "VAE.pt")
    unet_saved = load(BasicUNetNoSkip(), saved / "UNet_NoSkip.pt")
    ae_out = ae(x)

    image_rows([
        ("Original", x),
        ("Autoencoder", ae_out),
        ("VAE (mean z)", vae.decode(vae.encode(x)[0])),
        ("Skip-free UNet", unet_saved(x)),
        ("30% noise input", noisy),
        ("Skip-free UNet,\nnoisy input", unet_saved(noisy)),
    ], out / "reconstructions_saved_models.png",
        "Saved models on the first eight test digits (clean input unless labeled)")

    variants = []
    for prefix, make, label in VARIANTS:
        model = load(make(), results / "units" / f"{prefix}_seed{args.seed}" / "model.pt")
        variants.append((label, model))

    image_rows([("Original", x)] + [(label, m(x)) for label, m in variants] + [("Autoencoder", ae_out)],
               out / "reconstructions_unet_variants.png",
               f"UNet variants (training seed {args.seed}) on the first eight test digits, clean input")

    image_rows([("Saved skip-free UNet", generate(unet_saved))]
               + [(label, generate(m)) for label, m in variants],
               out / "generator_unet_variants.png",
               f"5-step generator from the same uniform noise (UNet variants: training seed {args.seed})")

    for name in ("reconstructions_saved_models.png", "reconstructions_unet_variants.png",
                 "generator_unet_variants.png"):
        print("wrote", out / name)


if __name__ == "__main__":
    main()
