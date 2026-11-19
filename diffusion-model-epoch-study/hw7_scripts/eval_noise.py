"""How much does the reported epoch loss vary when nothing about the model changes?

The reported number is the notebook's epoch loss: for 1,000 images in batches of 16 (63 batches, the
last of 8), draw one timestep t from 0 to 999 and one Gaussian noise per image, take the mean squared
error between the predicted and the true noise for each batch, and average the 63 batch values. This
script computes that number with the 50-epoch checkpoint's weights frozen, once per seed, so any spread
between seeds is the noise of the measurement itself.

The butterfly training images are not used: the 1,000 images are the run's 120 final samples, read
back from its figures by sample_statistics.py and each used 8 or 9 times, with the notebook's random
horizontal flip and scaling to [-1, 1]. The absolute loss on these stand-in images differs from the
loss on the training photos; the relative spread is the comparable quantity.

Usage:
    python eval_noise.py --checkpoint ../GA7Fepoch50.pt --seeds 1 2 3 4 5 6   # about 2.6 min per seed on two CPU threads
    python eval_noise.py --summarize                                          # summary of the saved seeds

Outputs go to hw7_output/eval_noise/: seed<N>.npz (image index, timestep, per-image loss, batch losses)
and summary.md.
"""
import argparse
import glob
import json
import os
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / 'hw7_output' / 'colab_results' / 'hw7_results_20260208_185411'
OUT = ROOT / 'hw7_output' / 'eval_noise'


def run_seeds(checkpoint, seeds, out_dir):
    import torch
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '2')))
    from diffusers import UNet2DModel, DDPMScheduler
    from sample_statistics import recover_samples

    model = UNet2DModel(in_channels=3, sample_size=64, block_out_channels=(64, 128, 256, 512),
                        down_block_types=("DownBlock2D", "DownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D"),
                        up_block_types=("AttnUpBlock2D", "AttnUpBlock2D", "UpBlock2D", "UpBlock2D"))
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'))
    model.eval()
    sched = DDPMScheduler(num_train_timesteps=1000, beta_start=0.001, beta_end=0.02)
    samples, _ = recover_samples(RUN)
    imgs = torch.from_numpy(samples).permute(0, 3, 1, 2).float() / 255.0
    imgs = imgs * 2 - 1  # Normalize([0.5], [0.5])
    out_dir.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        t0 = time.time()
        g = torch.Generator().manual_seed(seed)
        order = torch.from_numpy(np.resize(np.arange(len(imgs)), 1000))[torch.randperm(1000, generator=g)]
        flip = torch.rand(1000, generator=g) < 0.5
        rec_img, rec_t, rec_loss, batch_losses = [], [], [], []
        for b0 in range(0, 1000, 16):
            idx = order[b0:b0 + 16]
            x = imgs[idx].clone()
            f = flip[b0:b0 + 16]
            x[f] = torch.flip(x[f], dims=[3])
            noise = torch.randn(x.shape, generator=g)
            t = torch.randint(0, 1000, (x.shape[0],), generator=g).long()
            xt = sched.add_noise(x, noise, t)
            with torch.no_grad():
                pred = model(xt, t, return_dict=False)[0]
            per = ((pred - noise) ** 2).mean(dim=(1, 2, 3))
            batch_losses.append(float(per.mean()))  # equals mse_loss over the batch
            rec_img += idx.tolist()
            rec_t += t.tolist()
            rec_loss += per.tolist()
        reported = float(np.mean(batch_losses))  # epoch_loss / batch_count, as in the notebook
        np.savez(out_dir / f'seed{seed}.npz', img=np.array(rec_img), t=np.array(rec_t),
                 loss=np.array(rec_loss), batch=np.array(batch_losses))
        print(f'seed {seed}: reported-style loss {reported:.6f}; {time.time() - t0:.0f} s', flush=True)


def summarize(out_dir, run_json):
    from scipy import stats
    files = sorted(glob.glob(str(out_dir / 'seed*.npz')), key=lambda f: int(Path(f).stem[4:]))
    if not files:
        raise SystemExit(f'No seed files in {out_dir}')
    seeds, reps, Ls, Ts = [], [], [], []
    for f in files:
        z = np.load(f)
        seeds.append(int(Path(f).stem[4:]))
        reps.append(z['batch'].mean())
        Ls.append(z['loss'])
        Ts.append(z['t'])
    reps = np.array(reps)
    L = np.concatenate(Ls)
    T = np.concatenate(Ts)
    n = len(reps)

    lines = ['# Evaluation noise of the reported loss\n\n',
             'Computed by `hw7_scripts/eval_noise.py` with the 50-epoch checkpoint frozen; stand-in images (the run\'s '
             '120 final samples, each used 8 or 9 times).\n\n',
             '| Seed | ' + ' | '.join(str(s) for s in seeds) + ' |\n',
             '|---' * (n + 1) + '|\n',
             '| Reported-style loss | ' + ' | '.join(f'{r:.6f}' for r in reps) + ' |\n\n']
    sd = reps.std(ddof=1)
    lines.append(f'- Across seeds: mean {reps.mean():.5f}, SD {sd:.5f} ({sd / reps.mean() * 100:.1f}% of the mean), '
                 f'range {reps.min():.5f} to {reps.max():.5f}.\n')
    if n >= 2:
        lo = sd * np.sqrt((n - 1) / stats.chi2.ppf(0.975, n - 1)) / reps.mean() * 100
        hi = sd * np.sqrt((n - 1) / stats.chi2.ppf(0.025, n - 1)) / reps.mean() * 100
        lines.append(f'- 95% interval for that relative SD (chi-square, {n} values): {lo:.1f}% to {hi:.1f}%.\n')
    sd1 = L.std(ddof=1)
    lines.append(f'- Per-image loss over all {len(L):,} draws: mean {L.mean():.5f}, SD {sd1:.5f}, median {np.median(L):.5f}, '
                 f'maximum {L.max():.4f}. If the 1,000 draws of one evaluation were independent, its SD would be '
                 f'SD / sqrt(1000) = {sd1 / np.sqrt(1000):.5f} ({sd1 / np.sqrt(1000) / L.mean() * 100:.1f}% of the mean); '
                 'this is a formula, not a second measurement.\n\n')

    lines.append('Per-image loss by timestep:\n\n| Timesteps | Draws | Mean loss | SD |\n|---|---|---|---|\n')
    edges = [0, 10, 25, 50, 100, 200, 300, 500, 700, 1000]
    for a, b in zip(edges[:-1], edges[1:]):
        m = (T >= a) & (T < b)
        lines.append(f'| {a} to {b - 1} | {m.sum()} | {L[m].mean():.4f} | {L[m].std(ddof=1):.4f} |\n')
    bins = T // 10
    present = np.unique(bins)
    var_within = np.mean([L[bins == k].var(ddof=1) for k in present if (bins == k).sum() > 1])
    # One-way decomposition: each bin's mean weighted by its number of draws.
    var_between = np.average([(L[bins == k].mean() - L.mean()) ** 2 for k in present],
                             weights=[(bins == k).sum() for k in present])
    lines.append(f'\nShare of the per-image variance between 10-step timestep bins: {var_between / L.var() * 100:.0f}%. '
                 f'If ten timesteps were drawn at random, with replacement, from each 10-step bin instead of 1,000 from '
                 f'the whole range, an equally weighted mean of the 1,000 draws would have an SD of about '
                 f'{np.sqrt(var_within / 1000):.5f}. Draws needed for an SD of 0.0001: about '
                 f'{(sd1 / 1e-4) ** 2:,.0f} from the whole range or {var_within / 1e-8:,.0f} drawn in equal numbers '
                 f'from each 10-step bin.\n\n')

    if run_json.exists():
        d = json.load(open(run_json))
        first = np.array([v['epoch_losses'][0] for k, v in sorted(d['results'].items(), key=lambda kv: int(kv[0]))])
        rel = first.std(ddof=1) / first.mean() * 100
        lines.append(f'For comparison, the run\'s ten first epochs (training images, same starting weights): mean '
                     f'{first.mean():.5f}, SD {first.std(ddof=1):.5f} ({rel:.1f}% of the mean).\n')
    (out_dir / 'summary.md').write_text(''.join(lines))
    print(f'Wrote {out_dir / "summary.md"}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--checkpoint', type=Path, default=ROOT / 'GA7Fepoch50.pt')
    ap.add_argument('--seeds', type=int, nargs='*', default=[])
    ap.add_argument('--summarize', action='store_true')
    ap.add_argument('--out', type=Path, default=OUT)
    args = ap.parse_args()
    if args.seeds:
        run_seeds(args.checkpoint, args.seeds, args.out)
    if args.summarize or not args.seeds:
        summarize(args.out, RUN / 'all_results.json')
