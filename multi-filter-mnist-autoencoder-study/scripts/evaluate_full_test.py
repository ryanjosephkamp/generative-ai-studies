"""Score saved filter models on all 10,000 MNIST test images, with baselines.

Default: the seven models of the five-epoch comparison (run 20260130_171202, the notebook's
2,135,569-parameter autoencoder). With --course_model, one checkpoint of the course autoencoder
(scripts/GA5A.py, 17,215,633 parameters) for one filter, such as the single-filter run's model.

Inputs and targets are built as the notebook and scripts build them: the digit as a [0, 1] tensor,
and the digit after one Pillow ImageFilter, also in [0, 1].

Each model's mean squared error (MSE) is compared with three predictions that use no trained model:
  identity       the input digit itself
  mean_image     the per-pixel mean of the filtered training images (all 60,000)
  affine_input   a * input + b, with a and b fitted by least squares on the 60,000 training pairs
and normalized three ways: by the target's pixel variance over all test pixels (global variance),
by its mean per-pixel variance across test images, and by the mean-image MSE.

Outputs (in --out_dir):
  full_test_summary.csv   one row per filter (columns described in full_test_summary.md)
  full_test_summary.md    the same numbers as tables, and the filter order under each measure
  per_image_mse.csv       model MSE for every test image and filter, with the digit label
  run_info.json           library versions, thread count, SHA-256 of each model and data file

Usage (from the project folder):
  python scripts/evaluate_full_test.py
  python scripts/evaluate_full_test.py --course_model \
      hw5_results/individual_filter_results/exp_20260130_145231/models/model_find_edges_20260130_145231.pt
"""
import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import PIL
import torch
import torchvision
from PIL import Image, ImageFilter

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

COMPARISON_RUN = REPO / "hw5_results/full_filter_comparison/filter_comparison_20260130_171202"
TIMESTAMP = "20260130_171202"

# Order used in the tables: the order of the comparison's test MSE.
FILTERS = {
    'BLUR': ImageFilter.BLUR,
    'SMOOTH': ImageFilter.SMOOTH,
    'EMBOSS': ImageFilter.EMBOSS,
    'SHARPEN': ImageFilter.SHARPEN,
    'EDGE_ENHANCE': ImageFilter.EDGE_ENHANCE,
    'FIND_EDGES': ImageFilter.FIND_EDGES,
    'CONTOUR': ImageFilter.CONTOUR,
}

SUBSET = 100  # the submitted comparison scored 100 random test images per filter


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_mnist(root: Path, train: bool):
    ds = torchvision.datasets.MNIST(root=str(root), train=train, download=True)
    return ds.data.numpy(), ds.targets.numpy()


def make_pairs(images: np.ndarray, filt) -> tuple:
    """Input and target arrays in [0, 1], float32, shape (N, 28, 28)."""
    x = images.astype(np.float32) / 255.0
    y = np.stack([np.asarray(Image.fromarray(a).filter(filt), dtype=np.uint8) for a in images])
    return x, y.astype(np.float32) / 255.0


def per_image(err: np.ndarray) -> np.ndarray:
    return err.reshape(len(err), -1).mean(axis=1, dtype=np.float64)


def predict(model, x: np.ndarray, batch: int) -> np.ndarray:
    out = []
    with torch.inference_mode():
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(x[i:i + batch]).unsqueeze(1)
            out.append(model(xb).squeeze(1).numpy())
    return np.concatenate(out)


def fit_baselines(train_imgs, filt, chunk=10000):
    """Mean filtered training image, and the least-squares a, b in target = a * input + b,
    both from the training pairs only."""
    n = sx = sy = sxx = sxy = 0.0
    sum_img = np.zeros((28, 28), dtype=np.float64)
    for i in range(0, len(train_imgs), chunk):
        x, y = make_pairs(train_imgs[i:i + chunk], filt)
        x64, y64 = x.astype(np.float64), y.astype(np.float64)
        n += x64.size
        sx += x64.sum()
        sy += y64.sum()
        sxx += (x64 * x64).sum()
        sxy += (x64 * y64).sum()
        sum_img += y64.sum(axis=0)
    a = (sxy / n - (sx / n) * (sy / n)) / (sxx / n - (sx / n) ** 2)
    b = sy / n - a * sx / n
    return (sum_img / len(train_imgs)).astype(np.float32), float(a), float(b)


def score_filter(name, filt, model, train_imgs, test_imgs, batch):
    mean_img, a, b = fit_baselines(train_imgs, filt)
    xte, yte = make_pairs(test_imgs, filt)

    pred = predict(model, xte, batch)
    se = per_image((pred - yte) ** 2)
    ae = per_image(np.abs(pred - yte))
    identity = per_image((xte - yte) ** 2)
    meanimg = per_image((mean_img[None] - yte) ** 2)
    affine = per_image((np.float32(a) * xte + np.float32(b) - yte) ** 2)

    n = len(se)
    sd = se.std()  # population SD of the per-image errors
    se100 = sd / np.sqrt(SUBSET) * np.sqrt((n - SUBSET) / (n - 1))
    target_var = yte.var(dtype=np.float64)
    pixel_var = yte.var(axis=0, dtype=np.float64).mean()
    mse = se.mean()
    row = {
        'filter': name,
        'model_mse': mse,
        'model_mae': ae.mean(),
        'per_image_sd': sd,
        'per_image_min': se.min(),
        'per_image_median': float(np.median(se)),
        'per_image_max': se.max(),
        'se_of_100_image_mean': se100,
        'identity_mse': identity.mean(),
        'mean_image_mse': meanimg.mean(),
        'affine_a': a,
        'affine_b': b,
        'affine_input_mse': affine.mean(),
        'target_mean': yte.mean(dtype=np.float64),
        'target_global_var': target_var,
        'target_pixel_var': pixel_var,
        'share_zero': float((yte == 0).mean()),
        'share_one': float((yte == 1).mean()),
        'model_over_identity': mse / identity.mean(),
        'model_over_affine_input': mse / affine.mean(),
        'model_over_global_var': mse / target_var,
        'model_over_pixel_var': mse / pixel_var,
        'model_over_mean_image': mse / meanimg.mean(),
    }
    return row, se


def fmt(v):
    return f"{v:.6f}" if isinstance(v, float) else v


def order(rows, key):
    ranked = sorted(rows, key=lambda r: r[key])
    return " < ".join(f"{r['filter']} {r[key]:.3f}" for r in ranked)


def write_markdown(rows, path: Path, title: str, models_note: str):
    lines = [f"# {title}", "",
             f"All {rows[0]['n_test']:,} MNIST test images. {models_note}", "",
             "## Model and baselines (MSE per pixel, averaged over images)", "",
             "| Filter | Model MSE | Model MAE | Identity | Affine input | Mean image | Model / identity | Model / affine input |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['filter']} | {r['model_mse']:.6f} | {r['model_mae']:.6f} | {r['identity_mse']:.6f} | "
                     f"{r['affine_input_mse']:.6f} | {r['mean_image_mse']:.6f} | {r['model_over_identity']:.2f} | "
                     f"{r['model_over_affine_input']:.2f} |")
    lines += ["", "## Normalized error", "",
              "| Filter | Target global variance | Target mean per-pixel variance | Model / global variance | Model / per-pixel variance | Model / mean image |",
              "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['filter']} | {r['target_global_var']:.6f} | {r['target_pixel_var']:.6f} | "
                     f"{r['model_over_global_var']:.3f} | {r['model_over_pixel_var']:.3f} | {r['model_over_mean_image']:.3f} |")
    lines += ["", "## Order, lowest first", "",
              f"- Model MSE: {order(rows, 'model_mse')}",
              f"- Model / global variance: {order(rows, 'model_over_global_var')}",
              f"- Model / per-pixel variance: {order(rows, 'model_over_pixel_var')}",
              f"- Model / mean image: {order(rows, 'model_over_mean_image')}",
              f"- Model / affine input: {order(rows, 'model_over_affine_input')}", ""]
    worse_id = [r['filter'] for r in rows if r['model_mse'] > r['identity_mse']]
    worse_aff = [r['filter'] for r in rows if r['model_mse'] > r['affine_input_mse']]
    lines += [f"- Model MSE above the identity baseline: {', '.join(worse_id) if worse_id else 'none'}.",
              f"- Model MSE above the affine-input baseline: {', '.join(worse_aff) if worse_aff else 'none'}.",
              "", "## Per-image spread", "",
              f"| Filter | Per-image SD | Min | Median | Max | SE of a {SUBSET}-image mean |",
              "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['filter']} | {r['per_image_sd']:.6f} | {r['per_image_min']:.6f} | {r['per_image_median']:.6f} | "
                     f"{r['per_image_max']:.6f} | {r['se_of_100_image_mean']:.6f} |")
    lines += ["", "Columns of `full_test_summary.csv`: `affine_a` and `affine_b` are the fitted scale and offset; "
              "`share_zero` and `share_one` are the shares of target pixels exactly 0 and 1; "
              f"`se_of_100_image_mean` is the standard error of the mean of {SUBSET} test images drawn without "
              "replacement (population SD over the square root of 100, times the finite-population factor).", ""]
    path.write_text("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument('--data_root', default=str(REPO / 'data'), help='torchvision MNIST root (downloads if missing)')
    p.add_argument('--models_dir', default=str(COMPARISON_RUN / 'models'),
                   help='folder with model_<filter>_20260130_171202.pt (comparison mode)')
    p.add_argument('--course_model', default=None, help='a GA5A checkpoint to score instead of the comparison models')
    p.add_argument('--filter', default='FIND_EDGES', choices=list(FILTERS), help='filter of --course_model')
    p.add_argument('--out_dir', default=None, help='default: <run folder>/full_test')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--batch', type=int, default=500)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    t0 = time.time()
    data_root = Path(args.data_root)
    train_imgs, _ = load_mnist(data_root, True)
    test_imgs, test_labels = load_mnist(data_root, False)

    if args.course_model:
        from GA5A import AutoEncoder as CourseAutoEncoder
        model_path = Path(args.course_model).resolve()
        jobs = [(args.filter, model_path, lambda: CourseAutoEncoder(in_channels=1, latent_dims=16))]
        if args.out_dir:
            out_dir = Path(args.out_dir)
        elif REPO in model_path.parents:
            out_dir = model_path.parent.parent / 'full_test'
        else:
            sys.exit("--course_model is outside the repository; pass --out_dir")
        title = f"Course model on {args.filter}: {model_path.name}"
        note = "Course autoencoder (scripts/GA5A.py, 17,215,633 parameters)."
    else:
        from notebook_model import AutoEncoder
        models_dir = Path(args.models_dir)
        jobs = [(f, models_dir / f"model_{f.lower()}_{TIMESTAMP}.pt", lambda: AutoEncoder(1, 16)) for f in FILTERS]
        missing = [str(m) for _, m, _ in jobs if not m.exists()]
        if missing:
            sys.exit("Missing model files:\n  " + "\n  ".join(missing))
        out_dir = Path(args.out_dir) if args.out_dir else COMPARISON_RUN / 'full_test'
        title = f"Five-epoch comparison {TIMESTAMP}: all test images"
        note = "Notebook autoencoder (scripts/notebook_model.py, 2,135,569 parameters), one model per filter."
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, per_img, model_hashes = [], {}, {}
    for name, path, build in jobs:
        t1 = time.time()
        model = build()
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        model.eval()
        model_hashes[path.name] = sha256(path)
        row, se = score_filter(name, FILTERS[name], model, train_imgs, test_imgs, args.batch)
        row['n_test'] = len(se)
        rows.append(row)
        per_img[name] = se
        print(f"{name:13s} model {row['model_mse']:.6f}  identity {row['identity_mse']:.6f}  "
              f"affine {row['affine_input_mse']:.6f}  mean image {row['mean_image_mse']:.6f}  "
              f"({time.time() - t1:.1f} s)", flush=True)

    keys = list(rows[0].keys())
    with open(out_dir / 'full_test_summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(v) for k, v in r.items()})
    with open(out_dir / 'per_image_mse.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['test_index', 'label'] + list(per_img))
        for i in range(len(test_labels)):
            w.writerow([i, int(test_labels[i])] + [f"{per_img[k][i]:.7f}" for k in per_img])
    write_markdown(rows, out_dir / 'full_test_summary.md', title, note)

    raw = data_root / 'MNIST' / 'raw'
    info = {
        'date': datetime.now().strftime('%Y-%m-%d %H:%M'),
        'python': platform.python_version(), 'torch': torch.__version__,
        'torchvision': torchvision.__version__, 'numpy': np.__version__, 'pillow': PIL.__version__,
        'device': 'cpu', 'threads': args.threads, 'seconds': round(time.time() - t0, 1),
        'models_sha256': model_hashes,
        'mnist_sha256': {p.name: sha256(p) for p in sorted(raw.glob('*-ubyte'))},
    }
    (out_dir / 'run_info.json').write_text(json.dumps(info, indent=2) + "\n")
    print(f"Wrote {out_dir} in {time.time() - t0:.0f} s")


if __name__ == '__main__':
    main()
