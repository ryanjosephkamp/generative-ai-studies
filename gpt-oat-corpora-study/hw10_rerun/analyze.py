# Author: Ryan Kamp
# Course: CS6078 Generative AI
# Assignment: Assignment 10 – GPT from Scratch
# analyze.py

"""Analysis of the held-out rerun: sensitivity rankings, cross-text transfer, and seed spread.

Reads the unit files rerun.py writes and produces tables (CSV), figures (PNG), and a Markdown
summary. Every sweep counts the baseline as one of its values. Everything is computed for both
held-out scores: the native score (windows of the model's own context length) and the
fixed-context score (the same tokens for every model, each from exactly the previous 32).

  1. Sensitivity per text and parameter: the range of the seed-mean held-out loss over the
     parameter's values, and the largest drop from the baseline. With few seeds the range is
     biased upward for a nearly flat sweep; the table gives the range a flat sweep would show
     from seed noise alone.
  2. Rank agreement between texts: Kendall's tau-b and Spearman's rho for each pair of texts,
     Kendall's W for all three; with all 7 parameters and without iterations (6).
  3. Configuration transfer: Spearman's rho between two texts' 25 seed-mean losses, and the
     regret of using one text's best value of a parameter on another text.
  4. Seed spread: every statistic is also computed from each seed's own losses (every
     configuration runs with every seed; two runs of one seed start from the same weights
     when their parameter shapes match, and see the same batches when their batch size and
     context match), and the minimum and maximum over seeds are reported as a range. This is
     not a confidence interval; with three seeds a percentile bootstrap covers far less than
     its nominal level.
  5. Named contrasts: seed-paired differences with t intervals (n_seeds - 1 degrees of
     freedom), unadjusted for the number of contrasts.
  6. Noise floor: the seed-to-seed standard deviation; gaps under twice it are not ranked.
  7. The new training and held-out losses next to the March training-batch loss.

Usage:
    python hw10_rerun/analyze.py --results DIR --out DIR [--no-figures]
"""

import argparse
import glob
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.stats import t as t_dist

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import design as D  # noqa: E402

PARAMS = D.PARAMS
TEXTS = list(D.TEXTS)
TEXT_PAIRS = list(itertools.combinations(range(len(TEXTS)), 2))
# The March study's standard-preset results.csv for each text, copied unchanged from
# hw10_experiments/standard_<name>/results/ (training-batch loss, seed 42).
MARCH_DIR = os.path.join(HERE, "march")

METRICS = {
    "heldout": "native held-out loss (windows of the model's own context length)",
    "fixed": "fixed-context held-out loss (the same tokens for every model, previous 32 tokens)",
}

# Contrasts named before the results: (configuration, reference, question).
CONTRASTS = [
    ("learning_rate=0.003", "max_iters=1000", "Learning rate 0.003 against the baseline's 0.001"),
    ("n_embd=256", "max_iters=1000", "Embedding size 256 against the baseline's 128"),
    ("n_embd=512", "max_iters=1000", "Embedding size 512 against the baseline's 128"),
    ("max_iters=2000", "max_iters=1000", "2,000 steps against the baseline's 1,000"),
    ("max_iters=10000", "max_iters=1000", "10,000 steps against the baseline's 1,000"),
    ("batch_size=64", "max_iters=1000", "Batch 64 against the baseline's 32"),
    ("block_size=256", "block_size=32", "Context 256 against context 32"),
]

# Expected range of k independent standard normal draws (d2 in quality-control tables).
D2 = {2: 1.128, 3: 1.693, 4: 2.059, 5: 2.326}


# ── Loading ─────────────────────────────────────────────────────────────

def load_results(results_dir):
    """Read every unit file. Returns (runs, curves, smoke).

    runs: one row per (text, design row, seed) at the row's configured step.
    curves: one row per (text, training run, seed, scoring step).
    """
    paths = sorted(glob.glob(os.path.join(results_dir, "units", "*", "seed*", "*.json")))
    if not paths:
        raise SystemExit(f"no unit files under {results_dir}/units")
    runs, curves, smoke = [], [], set()
    for p in paths:
        with open(p) as f:
            u = json.load(f)
        smoke.add(u["smoke"])
        by_step = {c["step"]: c for c in u["checkpoints"]}
        for c in u["checkpoints"]:
            curves.append({"text": u["text"], "run": u["run"], "seed": u["seed"],
                           "batch_size": u["config"]["batch_size"],
                           "block_size": u["config"]["block_size"],
                           "param_count": u["param_count"],
                           "fixed_context_loss": np.nan, **c})
        for r in u["rows"]:
            c = by_step[r["step"]]
            runs.append({"text": u["text"], "row": r["row"], "param": r["param"],
                         "label": r["label"], "seed": u["seed"], "step": r["step"],
                         "heldout": c["heldout_loss"],
                         "fixed": c.get("fixed_context_loss", np.nan),
                         "train": c["train_loss"], "gap": c["gap"],
                         "passes": c["passes"], "tokens_seen": c["tokens_seen"],
                         "param_count": u["param_count"],
                         "seconds": c.get("train_seconds", np.nan)})
    if len(smoke) != 1:
        raise SystemExit("results mix smoke-test and full units")
    return pd.DataFrame(runs), pd.DataFrame(curves), smoke.pop()


def cube(runs, metric):
    """Array [text, row, seed] of one metric; checks every cell has the same seeds."""
    seeds = sorted(runs.seed.unique())
    out = np.full((len(TEXTS), 25, len(seeds)), np.nan)
    for (t, r, s), v in runs.set_index(["text", "row", "seed"])[metric].items():
        out[TEXTS.index(t), r - 1, seeds.index(s)] = v
    missing = np.argwhere(np.isnan(out))
    if len(missing):
        cells = [f"{TEXTS[t]} row {r + 1} seed {seeds[s]}" for t, r, s in missing[:10]]
        raise SystemExit(f"{len(missing)} {metric} results missing, for example: {', '.join(cells)}")
    return out, seeds


def load_march():
    """March training-batch loss (standard preset) as an array [text, row]; NaN if missing."""
    out = np.full((len(TEXTS), 25), np.nan)
    labels = {c["label"]: c["row"] for c in D.configurations()}
    for ti, key in enumerate(TEXTS):
        path = os.path.join(MARCH_DIR, f"{key}.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        for label, loss in zip(df.run_label, df.final_loss):
            if label in labels:
                out[ti, labels[label] - 1] = loss
    return out


# ── Statistics ──────────────────────────────────────────────────────────

SWEEP_IDX = {p: np.array(D.sweep_rows(p)) - 1 for p in PARAMS}   # baseline counted
BASE_IDX = D.baseline_row() - 1
ROW_OF = {c["label"]: c["row"] for c in D.configurations()}


def sensitivities(M):
    """From losses M[..., text, row]: range, drop from baseline, and best row per parameter.

    Returns arrays [..., text, parameter]; best rows are 1-based design rows.
    """
    rng, drop, best = [], [], []
    for p in PARAMS:
        sub = M[..., SWEEP_IDX[p]]
        rng.append(sub.max(-1) - sub.min(-1))
        drop.append(M[..., BASE_IDX] - sub.min(-1))
        best.append(SWEEP_IDX[p][sub.argmin(-1)] + 1)
    return np.stack(rng, -1), np.stack(drop, -1), np.stack(best, -1)


def tau_b(x, y):
    """Kendall's tau-b along the last axis (vectorized over leading axes)."""
    i, j = np.triu_indices(x.shape[-1], 1)
    dx = np.sign(x[..., i] - x[..., j])
    dy = np.sign(y[..., i] - y[..., j])
    n0 = len(i)
    tx = (dx == 0).sum(-1)
    ty = (dy == 0).sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (dx * dy).sum(-1) / np.sqrt((n0 - tx) * (n0 - ty))


def spearman(x, y):
    """Spearman's rho along the last axis (average ranks for ties)."""
    rx = rankdata(x, axis=-1)
    ry = rankdata(y, axis=-1)
    rx = rx - rx.mean(-1, keepdims=True)
    ry = ry - ry.mean(-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (rx * ry).sum(-1) / np.sqrt((rx ** 2).sum(-1) * (ry ** 2).sum(-1))


def kendall_w(S):
    """Kendall's W for S[..., rater, item] with the tie correction; ranks larger first."""
    r = rankdata(-S, axis=-1)
    m, n = S.shape[-2], S.shape[-1]
    R = r.sum(-2)
    ss = ((R - R.mean(-1, keepdims=True)) ** 2).sum(-1)
    flat = r.reshape(-1, n)
    ties = np.array([sum(c ** 3 - c for c in np.unique(row, return_counts=True)[1]) for row in flat])
    T = ties.reshape(r.shape[:-1]).sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return 12 * ss / (m ** 2 * (n ** 3 - n) - m * T)


def statistics(M):
    """All analysis statistics from losses M[..., text, row] (leading axes: seeds, if any)."""
    rng, drop, best = sensitivities(M)
    out = {"range": rng, "drop": drop, "best": best}
    for label, cols in [("7", slice(None)), ("6", slice(1, None))]:   # 6: without iterations
        S = rng[..., cols]
        for a, b in TEXT_PAIRS:
            out[f"tau_{label}_{a}{b}"] = tau_b(S[..., a, :], S[..., b, :])
            out[f"rho_{label}_{a}{b}"] = spearman(S[..., a, :], S[..., b, :])
        out[f"W_{label}"] = kendall_w(S)
    for a, b in TEXT_PAIRS:
        out[f"transfer_{a}{b}"] = spearman(M[..., a, :], M[..., b, :])
    # Regret of using text a's best value of each parameter on text b.
    regret = np.zeros(M.shape[:-2] + (len(TEXTS), len(TEXTS), len(PARAMS)))
    for k, p in enumerate(PARAMS):
        sub = M[..., SWEEP_IDX[p]]
        pick = sub.argmin(-1)                           # [..., text]
        for a in range(len(TEXTS)):
            for b in range(len(TEXTS)):
                chosen = np.take_along_axis(sub[..., b, :], pick[..., a, None], -1)[..., 0]
                regret[..., a, b, k] = chosen - sub[..., b, :].min(-1)
    out["regret"] = regret
    # Order of each pair of parameters by range: +1, -1, or 0 per text.
    pairs = list(itertools.combinations(range(len(PARAMS)), 2))
    out["pair_sign"] = np.stack([np.sign(rng[..., i] - rng[..., j]) for i, j in pairs], -1)
    return out


def seed_range(per_seed, key):
    """Minimum and maximum of a statistic over the seeds' own values."""
    return np.nanmin(per_seed[key], 0), np.nanmax(per_seed[key], 0)


def paired_t(diffs):
    """Mean, t interval (n - 1 degrees of freedom, 95%), and SD of seed-paired differences."""
    n = len(diffs)
    mean = float(np.mean(diffs))
    if n < 2:
        return mean, np.nan, np.nan, np.nan
    sd = float(np.std(diffs, ddof=1))
    half = t_dist.ppf(0.975, n - 1) * sd / np.sqrt(n)
    return mean, mean - half, mean + half, sd


def noise_floor(L):
    """Per text: pooled seed-to-seed SD (root mean square over configurations) and the max."""
    sd = L.std(-1, ddof=1) if L.shape[-1] > 1 else np.full(L.shape[:-1], np.nan)
    return sd, np.sqrt((sd ** 2).mean(-1)), sd.max(-1)


def ranking_text(values, names, threshold):
    """Ranking, largest first; neighbors closer than the threshold are joined by '≈'."""
    order = np.argsort(-values, kind="stable")
    parts = [names[order[0]]]
    for prev, cur in zip(order[:-1], order[1:]):
        sep = " ≈ " if values[prev] - values[cur] < threshold else " > "
        parts.append(sep + names[cur])
    return "".join(parts)


def fmt_value(v):
    return f"{v:g}" if isinstance(v, float) else str(v)


# ── Tables ──────────────────────────────────────────────────────────────

def metric_tables(runs, curves, metric, march):
    """Every table for one held-out score."""
    L, seeds = cube(runs, metric)
    Ltr, _ = cube(runs, "train")
    M, Mtr = L.mean(-1), Ltr.mean(-1)
    n_seeds = len(seeds)
    sd, pooled, sd_max = noise_floor(L)
    threshold = 2 * pooled

    point = statistics(M)
    per_seed = statistics(np.moveaxis(L, -1, 0))
    rng_of = lambda key: seed_range(per_seed, key)   # noqa: E731

    configs = {c["row"]: c for c in D.configurations()}
    t = {}

    rows = []
    for ti, key in enumerate(TEXTS):
        for r in range(25):
            c = configs[r + 1]
            rows.append({"metric": metric, "text": key, "row": r + 1, "param": c["param"],
                         "label": c["label"], "mean": M[ti, r], "seed_sd": sd[ti, r],
                         "seed_min": L[ti, r].min(), "seed_max": L[ti, r].max(),
                         "train_mean": Mtr[ti, r], "gap_mean": M[ti, r] - Mtr[ti, r],
                         "march_training_batch_loss": march[ti, r]})
    t["cells"] = pd.DataFrame(rows)

    lo_r, hi_r = rng_of("range")
    lo_d, hi_d = rng_of("drop")
    march_rng = sensitivities(march)[0] if not np.isnan(march).all() else np.full((3, 7), np.nan)
    rows = []
    for ti, key in enumerate(TEXTS):
        order = np.argsort(-point["range"][ti], kind="stable")
        rank = np.empty(len(PARAMS), int)
        rank[order] = np.arange(1, len(PARAMS) + 1)
        for k, p in enumerate(PARAMS):
            sub = SWEEP_IDX[p]
            vals = M[ti, sub]
            srt = np.sort(vals)
            flat = D2[len(sub)] * pooled[ti] / np.sqrt(n_seeds)
            best_row = point["best"][ti, k]
            rows.append({
                "metric": metric, "text": key, "param": p, "rank": rank[k],
                "range": point["range"][ti, k],
                "range_seed_min": lo_r[ti, k], "range_seed_max": hi_r[ti, k],
                "flat_sweep_range": flat,
                "near_flat": bool(point["range"][ti, k] < 2 * flat),
                "drop_from_baseline": point["drop"][ti, k],
                "drop_seed_min": lo_d[ti, k], "drop_seed_max": hi_d[ti, k],
                "best_value": fmt_value(D.row_value(best_row, p)),
                "best_loss": srt[0],
                "best_margin": srt[1] - srt[0],
                "best_within_noise": bool(srt[1] - srt[0] < threshold[ti]),
                "baseline_loss": M[ti, BASE_IDX],
                "worst_value": fmt_value(D.row_value(int(sub[vals.argmax()]) + 1, p)),
                "values_counted": len(sub),
                "march_range_baseline_counted": march_rng[ti, k],
            })
    t["sensitivity"] = pd.DataFrame(rows)

    rows = []
    for label in ("7", "6"):
        for a, b in TEXT_PAIRS:
            for stat in ("tau", "rho"):
                key = f"{stat}_{label}_{a}{b}"
                lo, hi = rng_of(key)
                rows.append({"metric": metric, "parameters": int(label),
                             "texts": f"{TEXTS[a]} vs {TEXTS[b]}",
                             "statistic": "Kendall tau-b" if stat == "tau" else "Spearman rho",
                             "value": point[key], "seed_min": lo, "seed_max": hi})
        lo, hi = rng_of(f"W_{label}")
        rows.append({"metric": metric, "parameters": int(label), "texts": "all three",
                     "statistic": "Kendall W", "value": point[f"W_{label}"],
                     "seed_min": lo, "seed_max": hi})
    t["rank_agreement"] = pd.DataFrame(rows)

    rows = []
    for n, (i, j) in enumerate(itertools.combinations(range(len(PARAMS)), 2)):
        signs = point["pair_sign"][..., n]
        ps = per_seed["pair_sign"][..., n]                     # [seed, text]
        row = {"metric": metric, "param_a": PARAMS[i], "param_b": PARAMS[j],
               "order_per_text": " / ".join(">" if s > 0 else "<" if s < 0 else "=" for s in signs),
               "same_order_all_texts": bool(abs(signs.sum()) == len(TEXTS)),
               "seeds_same_order_all_texts": int((np.abs(ps.sum(-1)) == len(TEXTS)).sum()),
               "seeds": n_seeds}
        rows.append(row)
    t["pair_order"] = pd.DataFrame(rows)

    rows = []
    for a, b in TEXT_PAIRS:
        lo, hi = rng_of(f"transfer_{a}{b}")
        rows.append({"metric": metric, "texts": f"{TEXTS[a]} vs {TEXTS[b]}",
                     "spearman_rho_25": point[f"transfer_{a}{b}"], "seed_min": lo, "seed_max": hi})
    t["transfer"] = pd.DataFrame(rows)

    lo_g, hi_g = rng_of("regret")
    rows = []
    for k, p in enumerate(PARAMS):
        for a in range(len(TEXTS)):
            for b in range(len(TEXTS)):
                if a == b:
                    continue
                rows.append({"metric": metric, "param": p, "best_on": TEXTS[a], "used_on": TEXTS[b],
                             "value_from": fmt_value(D.row_value(point["best"][a, k], p)),
                             "best_value_on_target": fmt_value(D.row_value(point["best"][b, k], p)),
                             "regret": point["regret"][a, b, k], "seed_min": lo_g[a, b, k],
                             "seed_max": hi_g[a, b, k],
                             "regret_within_noise": bool(point["regret"][a, b, k] < threshold[b])})
    t["regret"] = pd.DataFrame(rows)

    rows = []
    for ti, key in enumerate(TEXTS):
        for a, b, question in CONTRASTS:
            d = L[ti, ROW_OF[a] - 1] - L[ti, ROW_OF[b] - 1]
            mean, lo, hi, dsd = paired_t(d)
            rows.append({"metric": metric, "text": key, "contrast": f"{a} minus {b}",
                         "question": question, "mean_difference": mean, "t_lo": lo, "t_hi": hi,
                         "df": n_seeds - 1, "seed_differences": " ".join(f"{x:.6f}" for x in d),
                         "excludes_zero": bool(np.isfinite(lo) and (lo > 0 or hi < 0))})
    t["contrasts"] = pd.DataFrame(rows)

    t["noise"] = pd.DataFrame({"metric": metric, "text": TEXTS, "seeds": n_seeds,
                               "pooled_sd": pooled, "max_sd": sd_max,
                               "max_sd_config": [configs[int(np.nanargmax(sd[i])) + 1]["label"]
                                                 if np.isfinite(sd[i]).any() else ""
                                                 for i in range(len(TEXTS))],
                               "threshold_2sd": threshold})

    # Batch and context sweeps against the baseline shape at the same tokens seen.
    curve_col = "heldout_loss" if metric == "heldout" else "fixed_context_loss"
    long = curves[curves.run == D.LONG_RUN]
    rows = []
    for ti, key in enumerate(TEXTS):
        for p in ("batch_size", "block_size"):
            for r in SWEEP_IDX[p] + 1:
                if r - 1 == BASE_IDX:
                    continue
                sel = runs[(runs.text == key) & (runs.row == r)]
                tokens = sel.tokens_seen.iloc[0]
                match = long[(long.text == key) & (long.tokens_seen == tokens)]
                base = match.groupby("seed")[curve_col].first().mean() if len(match) else np.nan
                rows.append({"metric": metric, "text": key, "label": configs[r]["label"],
                             "tokens_seen": tokens, "passes": sel.passes.iloc[0],
                             "loss_mean": sel[metric].mean(),
                             "baseline_shape_step": int(match.step.iloc[0]) if len(match) else None,
                             "baseline_shape_loss": base,
                             "difference": sel[metric].mean() - base})
    t["matched_tokens"] = pd.DataFrame(rows)

    meta = {"seeds": seeds, "threshold": threshold, "L": L, "M": M, "point": point,
            "per_seed": per_seed}
    return t, meta


def build_tables(runs, curves, smoke):
    march = load_march()
    tables, metas = {}, {}
    for metric in METRICS:
        t, meta = metric_tables(runs, curves, metric, march)
        metas[metric] = meta
        for name, df in t.items():
            tables.setdefault(name, []).append(df)
    tables = {name: pd.concat(dfs, ignore_index=True) for name, dfs in tables.items()}
    c = tables["cells"]
    native = c[c.metric == "heldout"]
    fixed = c[c.metric == "fixed"].set_index(["text", "row"])["mean"]
    old = native[["text", "row", "label", "march_training_batch_loss", "train_mean", "mean"]]
    old = old.rename(columns={"mean": "heldout_mean"}).copy()
    old["fixed_context_mean"] = [fixed[(t, r)] for t, r in zip(old.text, old.row)]
    tables["old_vs_new"] = old
    meta = {"smoke": smoke, "march": march, "metrics": metas, "seeds": metas["heldout"]["seeds"]}
    return tables, meta


# ── Figures ─────────────────────────────────────────────────────────────

COLORS = {"shakespeare": "#2a78d6", "bible": "#eb6834", "war_of_the_worlds": "#1baf7a"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
METRIC_FILE = {"heldout": "native", "fixed": "fixed_context"}
METRIC_TITLE = {"heldout": "Native held-out loss", "fixed": "Fixed-context held-out loss"}


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def make_figures(t, meta, curves, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelcolor": INK,
                         "axes.titlecolor": INK, "legend.frameon": False})
    os.makedirs(fig_dir, exist_ok=True)
    march = meta["march"]
    native = meta["metrics"]["heldout"]
    M, L = native["M"], native["L"]
    files = []
    plain = FuncFormatter(lambda v, _: f"{v:g}")

    def save(fig, name):
        fig.savefig(os.path.join(fig_dir, name), dpi=160, bbox_inches="tight")
        plt.close(fig)
        files.append(name)

    # 1. Learning curves of the long run.
    long = curves[curves.run == D.LONG_RUN]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=False)
    march_steps = [D.row_value(r, "max_iters") for r in D.sweep_rows("max_iters")]
    for ax, key in zip(axes, TEXTS):
        d = long[long.text == key]
        for col, ls, name in (("heldout_loss", "-", "held-out, native"),
                              ("fixed_context_loss", ":", "held-out, fixed context"),
                              ("train_loss", "--", "training")):
            g = d.groupby("step")[col]
            ax.plot(g.mean().index, g.mean().values, ls, color=COLORS[key], lw=2, label=name)
            if col == "heldout_loss":
                ax.fill_between(g.min().index, g.min().values, g.max().values,
                                color=COLORS[key], alpha=0.18, lw=0)
        mi = TEXTS.index(key)
        rows = np.array(D.sweep_rows("max_iters")) - 1
        if not meta["smoke"] and not np.isnan(march[mi, rows]).all():
            ax.plot(march_steps, march[mi, rows], "o", mfc="white", mec=INK2, ms=6,
                    label="March training batch")
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(plain)
        ax.set_title(D.TEXT_TITLES[key])
        ax.set_xlabel("Steps")
        n_train = d.tokens_seen.iloc[0] / d.passes.iloc[0]
        tokens_per_step = d.tokens_seen.iloc[0] / d.step.iloc[0]
        sec = ax.secondary_xaxis("top", functions=(lambda s, k=tokens_per_step / n_train: s * k,
                                                   lambda p, k=tokens_per_step / n_train: p / k))
        sec.set_xlabel("Passes over the training part", color=INK2, fontsize=8)
        sec.tick_params(colors=INK2, labelsize=8)
        sec.xaxis.set_major_formatter(plain)
        style(ax)
    axes[0].set_ylabel("Loss (nats per token); shading: seed range")
    axes[0].legend(fontsize=7)
    save(fig, "fig1_learning_curves.png")

    # 2. Sweeps: native held-out loss against each parameter's values, baseline included.
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.6))
    for ax, p in zip(axes.flat, PARAMS):
        rows = np.array(D.sweep_rows(p)) - 1
        x = np.array([D.row_value(r + 1, p) for r in rows], float)
        for ti, key in enumerate(TEXTS):
            ax.errorbar(x, M[ti, rows], yerr=[M[ti, rows] - L[ti, rows].min(-1),
                                              L[ti, rows].max(-1) - M[ti, rows]],
                        fmt="o-", color=COLORS[key], lw=1.5, ms=4, capsize=2,
                        label=D.TEXT_TITLES[key])
        ax.axvline(D.BASELINE[p], color=INK2, lw=0.8, ls=":")
        if p in ("learning_rate", "max_iters", "n_embd", "batch_size", "block_size"):
            ax.set_xscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([fmt_value(D.row_value(r + 1, p)) for r in rows], fontsize=7)
        ax.minorticks_off()
        ax.set_title(D.PARAM_NAMES[p])
        style(ax)
    axes.flat[-1].axis("off")
    h, lab = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(h, lab, loc="center", fontsize=9, title_fontsize=8,
                         title="Native held-out loss, seed mean\nBars: seed range (min to max)\n"
                               "Dotted line: baseline value")
    axes[0, 0].set_ylabel("Held-out loss")
    axes[1, 0].set_ylabel("Held-out loss")
    fig.tight_layout()
    save(fig, "fig2_sweeps.png")

    s_all = t["sensitivity"]
    ra_all = t["rank_agreement"]
    for metric in METRICS:
        tag = METRIC_FILE[metric]
        # 3. Sensitivity with the seed range; March training-batch ranges hollow (native only).
        s = s_all[s_all.metric == metric]
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        for ti, key in enumerate(TEXTS):
            d = s[s.text == key].set_index("param").loc[PARAMS]
            y = np.arange(len(PARAMS)) + (ti - 1) * 0.22
            # The seed range is drawn as its own bar: the seed-mean range can fall outside it.
            ax.hlines(y, d.range_seed_min, d.range_seed_max, color=COLORS[key], lw=1.2)
            ax.plot(d["range"], y, "o", color=COLORS[key], ms=5, label=D.TEXT_TITLES[key])
            if metric == "heldout" and not meta["smoke"] and d.march_range_baseline_counted.notna().any():
                ax.plot(d.march_range_baseline_counted, y, "o", mfc="white", mec=COLORS[key], ms=5)
        ax.set_yticks(np.arange(len(PARAMS)))
        ax.set_yticklabels([D.PARAM_NAMES[p] for p in PARAMS])
        ax.invert_yaxis()
        xl = f"{METRIC_TITLE[metric]}: range over the parameter's values (seed mean)\n" \
             "Bars: range of the same statistic over the seeds' own values (not a confidence interval)"
        if metric == "heldout":
            xl += "\nHollow: March training-batch range (the March Bible was a different file)"
        ax.set_xlabel(xl, fontsize=8)
        ax.legend(fontsize=8, loc="lower right")
        style(ax)
        save(fig, f"fig3_sensitivity_{tag}.png")

        # 4. Rank agreement and a bump chart of ranks.
        ra = ra_all[ra_all.metric == metric]
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.3, 1]})
        d = ra[ra.statistic != "Kendall W"].reset_index(drop=True)
        for i, r in d.iterrows():
            c = "#2a78d6" if r.statistic == "Kendall tau-b" else "#eb6834"
            if np.isfinite(r.seed_min):
                ax.hlines(i, r.seed_min, r.seed_max, color=c, lw=1.2)
            ax.plot(r.value, i, "o" if r.parameters == 7 else "s", color=c, ms=5)
        ax.set_yticks(np.arange(len(d)))
        ax.set_yticklabels([f"{r.statistic.split()[1]}, {r.parameters} params: "
                            f"{r.texts.replace('_', ' ')}" for _, r in d.iterrows()], fontsize=7)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_xlim(-1.05, 1.05)
        ax.invert_yaxis()
        ax.set_xlabel(f"Rank agreement, {METRIC_TITLE[metric].lower()}\n"
                      "Bars: range over the seeds' own values", fontsize=8)
        style(ax)
        for p in PARAMS:
            ranks = [s[(s.text == key) & (s.param == p)]["rank"].iloc[0] for key in TEXTS]
            bx.plot(range(len(TEXTS)), ranks, "o-", lw=1.5, ms=5, color=INK2)
            bx.annotate(D.PARAM_NAMES[p], (len(TEXTS) - 1, ranks[-1]), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=7, color=INK)
        bx.set_xticks(range(len(TEXTS)))
        bx.set_xticklabels([D.TEXT_TITLES[k].replace(" ", "\n", 1) for k in TEXTS], fontsize=8)
        bx.set_yticks(range(1, len(PARAMS) + 1))
        bx.invert_yaxis()
        bx.set_ylabel("Sensitivity rank")
        bx.set_xlim(-0.2, len(TEXTS) - 1 + 0.9)
        style(bx)
        fig.tight_layout()
        save(fig, f"fig4_rank_agreement_{tag}.png")

    # 5. Generalization gap against passes, every run and scoring step.
    fig, ax = plt.subplots(figsize=(7, 4))
    for key in TEXTS:
        d = curves[curves.text == key]
        ax.scatter(d.passes, d.gap, s=8, color=COLORS[key], alpha=0.5, lw=0, label=D.TEXT_TITLES[key])
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(plain)
    ax.set_xlabel("Passes over the training part")
    ax.set_ylabel("Native held-out minus training loss")
    ax.legend(fontsize=8, markerscale=2)
    style(ax)
    save(fig, "fig5_gap_vs_passes.png")

    # 6. Configuration transfer between texts (native score).
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    tr = t["transfer"][t["transfer"].metric == "heldout"]
    for ax, (a, b), (_, r) in zip(axes, TEXT_PAIRS, tr.iterrows()):
        ax.scatter(M[a], M[b], s=18, color=INK2)
        ax.set_xlabel(f"{D.TEXT_TITLES[TEXTS[a]]} held-out loss")
        ax.set_ylabel(f"{D.TEXT_TITLES[TEXTS[b]]} held-out loss")
        seeds_txt = f"; seeds {r.seed_min:.2f} to {r.seed_max:.2f}" if np.isfinite(r.seed_min) else ""
        ax.set_title(f"Spearman ρ = {r.spearman_rho_25:.2f}{seeds_txt}", fontsize=9)
        style(ax)
    fig.tight_layout()
    save(fig, "fig6_config_transfer.png")

    # 7. March training-batch loss against the new held-out loss.
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for ti, key in enumerate(TEXTS):
        ax.scatter(march[ti], M[ti], s=18, color=COLORS[key], label=D.TEXT_TITLES[key])
    lim = [np.nanmin([np.nanmin(march), M.min()]) - 0.1, np.nanmax([np.nanmax(march), M.max()]) + 0.1]
    if np.all(np.isfinite(lim)):
        ax.plot(lim, lim, color=INK2, lw=0.8, ls=":")
    ax.set_xlabel("March training-batch loss (the March Bible was a different file)")
    ax.set_ylabel("Native held-out loss (seed mean)")
    ax.legend(fontsize=8)
    style(ax)
    save(fig, "fig7_old_vs_new.png")

    # 8. Context-length sweep under both scores.
    fixed = meta["metrics"]["fixed"]
    rows = np.array(D.sweep_rows("block_size")) - 1
    x = np.array([D.row_value(r + 1, "block_size") for r in rows], float)
    fig, ax = plt.subplots(figsize=(6, 4))
    for ti, key in enumerate(TEXTS):
        ax.plot(x, M[ti, rows], "o-", color=COLORS[key], lw=1.5, ms=4,
                label=f"{D.TEXT_TITLES[key]}, native")
        ax.plot(x, fixed["M"][ti, rows], "s--", color=COLORS[key], lw=1.5, ms=4, mfc="white",
                label=f"{D.TEXT_TITLES[key]}, fixed context")
    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([fmt_value(D.row_value(r + 1, "block_size")) for r in rows])
    ax.minorticks_off()
    ax.set_xlabel("Context length the model was trained with")
    ax.set_ylabel("Held-out loss (seed mean)")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    style(ax)
    save(fig, "fig8_context_both_scores.png")
    return files


# ── Summary ─────────────────────────────────────────────────────────────

def md_table(df, floatfmt=".3f"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else format(v, floatfmt))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def summary_md(t, meta, figures):
    n = len(meta["seeds"])
    lines = ["# Held-out rerun: analysis", ""]
    if meta["smoke"]:
        lines += ["**Smoke-test results** (scaled-down configurations); the numbers check the "
                  "pipeline, not the study.", ""]
    lines += [
        f"Seeds: {', '.join(map(str, meta['seeds']))}. Every sweep counts the baseline. Losses "
        "are nats per token. Two held-out scores: **native** (windows of the model's own "
        "context length, so the average context per scored token is about half the context "
        "length and differs across the context-length sweep) and **fixed context** (the same "
        f"tokens for every model, each predicted from exactly the previous "
        f"{D.fixed_context(meta['smoke'])} tokens).", "",
        f"**Seed ranges, not confidence intervals.** Each statistic is also computed from each "
        f"seed's own losses (every configuration runs with every seed; two runs of one seed start "
        "from the same weights when their parameter shapes match, and see the same batches when "
        "their batch size and context match); `seed_min` and `seed_max` "
        f"are the smallest and largest of those {n} values. With {n} seeds a percentile "
        "bootstrap covers far less than its nominal level, so none is reported. The named "
        f"contrasts give t intervals on seed-paired differences ({n - 1} degrees of freedom, "
        "95%, not adjusted for the number of contrasts).", "",
        "**Ranges near the noise are biased upward.** The maximum minus the minimum of noisy "
        "means can't be negative, so a nearly flat sweep still shows a positive range. "
        "`flat_sweep_range` is the range a flat sweep would show from seed noise alone "
        "(d2 for the number of values × pooled SD / √seeds); `near_flat` marks ranges under twice "
        "it. The best-value and regret tables pick the minimum on the same held-out set they "
        "report, so those minima are slightly optimistic and regret slightly high.", ""]
    for metric, title in METRICS.items():
        s = t["sensitivity"][t["sensitivity"].metric == metric]
        lines += [f"## {title[0].upper() + title[1:]}", "", "### Noise floor", "",
                  md_table(t["noise"][t["noise"].metric == metric].drop(columns="metric")), "",
                  "### Sensitivity rankings", ""]
        thr = meta["metrics"][metric]["threshold"]
        for ti, key in enumerate(TEXTS):
            d = s[s.text == key].set_index("param").loc[PARAMS]
            names = [D.PARAM_NAMES[p] for p in PARAMS]
            lines.append(f"- **{D.TEXT_TITLES[key]}** (range): "
                         + ranking_text(d["range"].to_numpy(), names, thr[ti]))
        lines += ["", "Neighbors closer than twice the pooled seed SD are joined by ≈ (not ranked).", ""]
        cols = ["text", "param", "rank", "range", "range_seed_min", "range_seed_max",
                "flat_sweep_range", "near_flat", "drop_from_baseline", "best_value",
                "best_within_noise"]
        if metric == "heldout":
            cols.append("march_range_baseline_counted")
        lines += [md_table(s[cols]), ""]
        if metric == "heldout":
            lines += ["`march_range_baseline_counted` is the March training-batch range with the "
                      "baseline counted; the March Bible was Project Gutenberg #10 with verse "
                      "numbers, not the committed `bible.txt`.", ""]
        for name, heading, fmt in [("contrasts", "Named contrasts (t intervals, seed-paired)", ".4f"),
                                   ("rank_agreement", "Rank agreement", ".3f"),
                                   ("pair_order", "Parameter pairs: same order on all three texts", ".2f"),
                                   ("transfer", "Configuration transfer", ".3f"),
                                   ("regret", "Regret of using one text's best value on another", ".3f"),
                                   ("matched_tokens", "Batch and context at matched tokens", ".3f")]:
            df = t[name][t[name].metric == metric].drop(columns="metric")
            lines += [f"### {heading}", "", md_table(df, fmt), ""]
    lines += ["## March training-batch loss against the new losses", "",
              "The March Bible was Project Gutenberg #10 with verse numbers; the rerun uses the "
              "committed `bible.txt`, so its Bible rows compare different texts.", "",
              md_table(t["old_vs_new"]), ""]
    lines += ["## Figures", ""] + [f"- `figures/{f}`" for f in figures] + [""]
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description="Analyze the held-out rerun's results.")
    p.add_argument("--results", required=True, help="folder rerun.py wrote (with units/)")
    p.add_argument("--out", required=True, help="folder for tables, figures, and summary.md")
    p.add_argument("--no-figures", action="store_true")
    args = p.parse_args(argv)

    runs, curves, smoke = load_results(args.results)
    t, meta = build_tables(runs, curves, smoke)
    tables = os.path.join(args.out, "tables")
    os.makedirs(tables, exist_ok=True)
    runs.sort_values(["text", "row", "seed"]).to_csv(os.path.join(tables, "runs.csv"), index=False)
    curves.sort_values(["text", "run", "seed", "step"]).to_csv(os.path.join(tables, "curves.csv"), index=False)
    for name, df in t.items():
        df.to_csv(os.path.join(tables, f"{name}.csv"), index=False)
    figures = [] if args.no_figures else make_figures(t, meta, curves, os.path.join(args.out, "figures"))
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(summary_md(t, meta, figures))
    print(f"analysis written to {args.out} ({len(runs)} results, {len(meta['seeds'])} seeds"
          f"{', smoke test' if smoke else ''})")
    return t, meta


if __name__ == "__main__":
    main()
