# make_numbers.py
# Writes the numbers and tables used by main.tex from the committed result files, so that the
# numbers in the paper are not typed by hand. Exceptions are listed in the paper's "Reproducing
# the results" section: the values in TYPED below and Table I's held-out starting points (`starts`
# in tables()). Settings come from hw10_rerun/design.py.
#
# Inputs (relative to the project folder):
#   hw10_rerun/results/units/<text>/seed<k>/*.json   one file per training run (the raw results)
#   hw10_rerun/results/DONE.json, env/session-*.json  the run's hardware, software, and texts
#   hw10_rerun/march/*.csv                            the March standard-preset results tables
#   hw10_rerun/analysis/tables/*.csv                  analyze.py's tables, used only as a check
#   hw10_training_texts/*.txt                         the three texts (for the samples check)
#
# Every statistic is computed here from the unit files at full precision and rounded once. Each
# one that analyze.py also stores is asserted against its table to 1e-9, so the two agree.
#
# Outputs (in paper/): numbers.tex, table_texts.tex, table_design.tex, table_sens.tex,
# table_contrasts.tex, table_tokens.tex
#
# Usage (from the project folder or from paper/):
#     python paper/make_numbers.py
# Standard library only.

import csv
import glob
import json
import math
import os
import statistics
import sys
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal
from itertools import combinations
from pathlib import Path

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
RERUN = ROOT / "hw10_rerun"
UNITS = RERUN / "results" / "units"
TABLES = RERUN / "analysis" / "tables"
MARCH = RERUN / "march"
sys.path.insert(0, str(RERUN))
import design as D  # noqa: E402  (the rerun's own design: texts, sweeps, seeds)

TEXTS = list(D.TEXTS)                      # shakespeare, bible, war_of_the_worlds
TAG = {"shakespeare": "s", "bible": "b", "war_of_the_worlds": "w"}
PARAMS = D.PARAMS
PTAG = {"max_iters": "it", "n_layer": "ly", "n_head": "hd", "n_embd": "em", "batch_size": "bt",
        "block_size": "cx", "learning_rate": "lr"}
PNAME = {"max_iters": "Iterations", "n_layer": "Layers", "n_head": "Heads", "n_embd": "Embedding",
         "batch_size": "Batch", "block_size": "Context", "learning_rate": "Learning rate"}
METRICS = {"h": "heldout", "f": "fixed"}   # native and fixed-context held-out loss
PAIRS = list(combinations(range(3), 2))
PAIRTAG = {(0, 1): "sb", (0, 2): "sw", (1, 2): "bw"}
CONTRASTS = [("lr3", "learning_rate=0.003", "max_iters=1000"),
             ("em256", "n_embd=256", "max_iters=1000"),
             ("em512", "n_embd=512", "max_iters=1000"),
             ("it2k", "max_iters=2000", "max_iters=1000"),
             ("it10k", "max_iters=10000", "max_iters=1000"),
             ("bt64", "batch_size=64", "max_iters=1000"),
             ("cx256", "block_size=256", "block_size=32")]
# Not among the contrasts named before the results (analyze.py does not compute them): printed
# with the same method, and labeled in the text as chosen after the results were seen.
POSTHOC = [("em64", "n_embd=64", "max_iters=1000"), ("it5k", "max_iters=5000", "max_iters=1000")]
D2 = {2: 1.128, 3: 1.693, 4: 2.059, 5: 2.326}   # analyze.py's expected range of k normal draws
T975_DF2 = 0.95 * math.sqrt(2 / (1 - 0.95 ** 2))  # t quantile, 2 df: closed form for nu = 2
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]

# Typed: held-out token types that never occur in the training part, and all held-out token
# types, per text. They need the GPT-2 tokenizer (tiktoken 0.9.0 with GPT-2's BPE files), which
# this script does not load; they were counted with it from the committed texts, split as
# design.py splits them.
TYPED = {"unseen_s": "441", "types_s": "3,881", "unseen_b": "656", "types_b": "4,796",
         "unseen_w": "444", "types_w": "2,282"}


# ---------------------------------------------------------------- formatting

def dec(x, n):
    """Round half up after removing float noise."""
    q = Decimal(1).scaleb(-n)
    return str(Decimal(repr(round(float(x), 10))).quantize(q, rounding=ROUND_HALF_UP))


def neg(s):
    return "$-$" + s[1:] if s.startswith("-") else s


def up(x, n=3):
    """Round up, for an upper bound that holds for the raw value."""
    s = str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-n), rounding=ROUND_CEILING))
    assert float(s) >= x
    return s


def down(x, n=3):
    """Round down, for a lower bound that holds for the raw value."""
    s = str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-n), rounding=ROUND_FLOOR))
    assert float(s) <= x
    return s


def v(x, n=3):
    """A value with a TeX minus when negative."""
    s = dec(x, n)
    if float(s) == 0:
        s = s.lstrip("-")
    return neg(s)


def sg(x, n=3):
    """A signed difference: +0.083 or $-$0.278."""
    s = dec(x, n)
    if float(s) == 0:
        return "+" + s.lstrip("-")
    return "+" + s if not s.startswith("-") else neg(s)


def grp(i):
    return f"{int(i):,}"


def val(x):
    """A setting value as the text writes it: 10,000, 0.0001, 64."""
    if isinstance(x, float) and x < 1:
        return f"{x:.4f}".rstrip("0")
    return f"{int(x):,}"


def close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


def rows(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))


def sd(xs):
    return statistics.stdev(xs)


# ---------------------------------------------------------------- statistics (as analyze.py)

def avg_ranks(xs, descending=False):
    """Average ranks (1 = smallest, or largest if descending), ties sharing their mean rank."""
    key = [(-x if descending else x) for x in xs]
    order = sorted(range(len(xs)), key=lambda i: key[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and key[order[j + 1]] == key[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def tau_b(x, y):
    n0 = conc = tx = ty = 0
    for i, j in combinations(range(len(x)), 2):
        dx = (x[i] > x[j]) - (x[i] < x[j])
        dy = (y[i] > y[j]) - (y[i] < y[j])
        n0 += 1
        conc += dx * dy
        tx += dx == 0
        ty += dy == 0
    return conc / math.sqrt((n0 - tx) * (n0 - ty))


def spearman(x, y):
    rx, ry = avg_ranks(x), avg_ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    a = [r - mx for r in rx]
    b = [r - my for r in ry]
    return sum(p * q for p, q in zip(a, b)) / math.sqrt(sum(p * p for p in a) * sum(q * q for q in b))


def kendall_w(S):
    """Kendall's W with the tie correction; S[rater][item], larger values ranked first."""
    m, n = len(S), len(S[0])
    R = [avg_ranks(row, descending=True) for row in S]
    tot = [sum(R[i][k] for i in range(m)) for k in range(n)]
    mean = sum(tot) / n
    ss = sum((t - mean) ** 2 for t in tot)
    T = 0
    for row in R:
        for val_ in set(row):
            c = row.count(val_)
            T += c ** 3 - c
    return 12 * ss / (m ** 2 * (n ** 3 - n) - m * T)


def paired_t(d):
    assert len(d) == 3
    m = sum(d) / 3
    half = T975_DF2 * sd(d) / math.sqrt(3)
    return m, m - half, m + half


# ---------------------------------------------------------------- loading

CONFIGS = D.configurations()
ROW = {c["label"]: c["row"] for c in CONFIGS}
BASE = D.baseline_row()
SWEEP = {p: D.sweep_rows(p) for p in PARAMS}       # rows, baseline counted, ordered by value


def load_units():
    """cell[(metric, text, row)] = [seed 0, 1, 2]; curve[(text, seed, step)] = checkpoint dict."""
    cell, curve, meta = {}, {}, {}
    paths = sorted(glob.glob(str(UNITS / "*" / "seed*" / "*.json")))
    units = []
    for p in paths:
        u = json.load(open(p))
        assert not u["smoke"] and not u["warnings"]
        units.append(u)
        by = {c["step"]: c for c in u["checkpoints"]}
        for r in u["rows"]:
            c = by[r["step"]]
            for m, key in (("heldout", "heldout_loss"), ("fixed", "fixed_context_loss"),
                           ("train", "train_loss"), ("gap", "gap"), ("passes", "passes"),
                           ("tokens", "tokens_seen")):
                cell.setdefault((m, u["text"], r["row"]), {})[u["seed"]] = c[key]
            meta[(u["text"], r["row"], u["seed"])] = {"params": u["param_count"], "step": r["step"]}
        if u["run"] == D.LONG_RUN:
            for c in u["checkpoints"]:
                curve[(u["text"], u["seed"], c["step"])] = c
    out = {k: [d[s] for s in D.SEEDS] for k, d in cell.items()}
    for k, d in cell.items():
        assert sorted(d) == list(D.SEEDS), k
    return out, curve, meta, units


def compute():
    N = dict(TYPED)
    cell, curve, meta, units = load_units()
    seeds = list(D.SEEDS)

    def L(metric, t, row):
        return cell[(metric, t, row)]

    def M(metric, t, row):
        return sum(L(metric, t, row)) / 3

    # ------------------------------------------------------------ run, design, environment
    done = json.load(open(RERUN / "results" / "DONE.json"))
    env = json.load(open(glob.glob(str(RERUN / "results" / "env" / "session-*.json"))[0]))
    assert done["units"] == len(units) == 3 * 3 * 21
    N["n_units"] = grp(len(units))
    n_cells = len({k for k in cell if k[0] == "heldout"})
    N["n_results"] = grp(n_cells * len(D.SEEDS))
    N["n_configs"] = str(len(CONFIGS))
    N["n_pairs"] = str(3 * len(CONFIGS))
    N["n_runs_per"] = str(len(D.training_runs()))
    N["n_steps"] = grp(sum(u["config"]["max_iters"] for u in units))
    N["n_sweep_values"] = str(sum(len(v_) for v_ in D.SWEEPS.values()))
    N["n_sweep_base"] = str(sum(D.BASELINE[p] in D.SWEEPS[p] for p in PARAMS))
    N["wall_s"] = grp(round(done["session_wall_seconds"]))
    N["wall_h"] = dec(done["session_wall_seconds"] / 3600, 1)
    N["gpu"] = done["gpu"]["name"].replace("NVIDIA ", "")
    N["gpu_mem"] = dec(done["gpu"]["memory_gb"], 1)
    N["v_torch"] = done["libraries"]["torch"].split("+")[0]
    N["v_cuda"] = done["gpu"]["torch_cuda_version"]
    N["v_tiktoken"] = done["libraries"]["tiktoken"]
    N["v_numpy_run"] = done["libraries"]["numpy"]
    N["v_python_run"] = env["python"].split()[0]
    pins = dict(l.strip().split("==") for l in open(ROOT / "requirements.txt") if "==" in l)
    assert pins["torch"] == N["v_torch"] and pins["tiktoken"] == N["v_tiktoken"]
    N["v_numpy"], N["v_pandas"], N["v_scipy"], N["v_mpl"] = pins["numpy"], pins["pandas"], pins["scipy"], pins["matplotlib"]
    fy, fm, fd = (int(x) for x in done["finished_utc"][:10].split("-"))   # the UTC date the run finished
    N["finish_date"] = f"{MONTHS[fm - 1]} {fd}, {fy}"
    N["finish_utc"] = done["finished_utc"][11:16]
    N["commit_run"] = done["git"]["commit"][:7]
    assert env["determinism"]["cuda_matmul_allow_tf32"] is False and env["determinism"]["deterministic_algorithms"]
    long_train = [u["train_seconds"] for u in units if u["run"] == D.LONG_RUN]
    base_like = [u["train_seconds"] for u in units if u["run"].startswith("learning_rate=")]
    N["t_long_lo"], N["t_long_hi"] = str(round(min(long_train))), str(round(max(long_train)))
    N["t_short_lo"], N["t_short_hi"] = dec(min(base_like), 1), dec(max(base_like), 1)

    # ------------------------------------------------------------ texts and split
    for t in TEXTS:
        k = TAG[t]
        e = env["texts"][t]
        assert e["tokens"] == D.TEXTS[t][1] == e["train_tokens"] + e["heldout_tokens"]
        assert e["train_tokens"] == D.split_point(e["tokens"])
        N[f"tok_{k}"] = grp(e["tokens"])
        N[f"ntr_{k}"] = grp(e["train_tokens"])
        N[f"nho_{k}"] = grp(e["heldout_tokens"])
        u = next(u_ for u_ in units if u_["text"] == t)
        assert (u["n_train"], u["n_heldout"]) == (e["train_tokens"], e["heldout_tokens"])
    N["ho_pct"] = str(round(100 * D.HELDOUT_FRACTION))
    N["tr_pct"] = str(100 - round(100 * D.HELDOUT_FRACTION))
    tok = [env["texts"][t]["tokens"] for t in TEXTS]
    N["tok_ratio_bw"] = dec(tok[1] / tok[2], 0)

    # ------------------------------------------------------------ model and parameter counts
    params = {}
    for (t, row, s), m in meta.items():
        params.setdefault(row, set()).add(m["params"])
    assert all(len(p) == 1 for p in params.values())
    params = {r: p.pop() for r, p in params.items()}
    N["p_base"] = grp(params[BASE])
    N["p_base_m"] = dec(params[BASE] / 1e6, 1)
    N["p_base_m2"] = dec(params[BASE] / 1e6, 2)
    for r, c in ((ROW["n_embd=64"], "p_em64"), (ROW["n_embd=256"], "p_em256"), (ROW["n_embd=512"], "p_em512"),
                 (ROW["n_layer=1"], "p_ly1"), (ROW["n_layer=8"], "p_ly8"), (ROW["block_size=256"], "p_cx256")):
        N[c] = grp(params[r])
        N[c + "_m"] = dec(params[r] / 1e6, 1)
    N["p_ratio512"] = dec(params[ROW["n_embd=512"]] / params[BASE], 2)
    tied = D.VOCAB_SIZE * D.BASELINE["n_embd"]
    N["p_tied"] = grp(tied)
    N["p_tied_pct"] = dec(100 * tied / params[BASE], 0)
    N["p_tied_pct512"] = dec(100 * D.VOCAB_SIZE * 512 / params[ROW["n_embd=512"]], 0)
    N["vocab"] = grp(D.VOCAB_SIZE)
    # 50,304 E + T E + 12 L E^2 (no biases, weightless layer norms), checked for every configuration
    for c in CONFIGS:
        g = c["config"]
        assert params[c["row"]] == D.VOCAB_SIZE * g["n_embd"] + g["block_size"] * g["n_embd"] + 12 * g["n_layer"] * g["n_embd"] ** 2

    # ------------------------------------------------------------ per-configuration means (asserted against cells.csv)
    cells_csv = {(r["metric"], r["text"], int(r["row"])): r for r in rows(TABLES / "cells.csv")}
    march = {}
    for t in TEXTS:
        for r in rows(MARCH / f"{t}.csv"):
            if r["run_label"] in ROW:
                march[(t, ROW[r["run_label"]])] = float(r["final_loss"])
    assert len(march) == 75
    for mk, metric in METRICS.items():
        for t in TEXTS:
            for row in range(1, 26):
                x = L(metric, t, row)
                c = cells_csv[(metric, t, row)]
                assert close(M(metric, t, row), c["mean"]) and close(sd(x), c["seed_sd"])
                assert close(M("train", t, row), c["train_mean"])
                assert close(M(metric, t, row) - M("train", t, row), c["gap_mean"])
                assert close(min(x), c["seed_min"]) and close(max(x), c["seed_max"])
                assert close(march[(t, row)], c["march_training_batch_loss"])
                k = f"{mk}_{TAG[t]}_{row}"
                N[k] = v(M(metric, t, row))
                N[f"sd{mk}_{TAG[t]}_{row}"] = v(sd(x))
                N[f"lo{mk}_{TAG[t]}_{row}"] = v(min(x))
                N[f"hi{mk}_{TAG[t]}_{row}"] = v(max(x))
    for t in TEXTS:
        for row in range(1, 26):
            k = f"{TAG[t]}_{row}"
            N[f"tr_{k}"] = v(M("train", t, row))
            N[f"gap_{k}"] = v(M("heldout", t, row) - M("train", t, row))
            N[f"mb_{k}"] = v(march[(t, row)])
            N[f"pass_{k}"] = dec(cell[("passes", t, row)][0], 1)

    # ------------------------------------------------------------ learning curves of the 10,000-step run
    cur_csv = {(r["text"], int(r["seed"]), int(r["step"])): r for r in rows(TABLES / "curves.csv")
               if r["run"] == D.LONG_RUN}
    for t in TEXTS:
        k = TAG[t]
        for step in D.LONG_CHECKPOINTS:
            h = [curve[(t, s, step)]["heldout_loss"] for s in seeds]
            f = [curve[(t, s, step)]["fixed_context_loss"] for s in seeds]
            tr = [curve[(t, s, step)]["train_loss"] for s in seeds]
            for s in seeds:
                for col in ("heldout_loss", "fixed_context_loss", "train_loss", "passes"):
                    assert close(curve[(t, s, step)][col], cur_csv[(t, s, step)][col])
            N[f"c_{k}_{step}"] = v(sum(h) / 3)
            N[f"cf_{k}_{step}"] = v(sum(f) / 3)
            N[f"ct_{k}_{step}"] = v(sum(tr) / 3)
            N[f"clo_{k}_{step}"] = v(min(h))
            N[f"chi_{k}_{step}"] = v(max(h))
            N[f"cp_{k}_{step}"] = dec(curve[(t, 0, step)]["passes"], 1)
            N[f"cg_{k}_{step}"] = v(sum(h) / 3 - sum(tr) / 3)
        # where each seed's held-out loss is lowest
        best = []
        for s in seeds:
            st = min(D.LONG_CHECKPOINTS, key=lambda x: curve[(t, s, x)]["heldout_loss"])
            best.append(st)
            N[f"cmin_{k}_seed{s}"] = grp(st)
            N[f"cminv_{k}_seed{s}"] = v(curve[(t, s, st)]["heldout_loss"])
        means = {st: sum(curve[(t, s, st)]["heldout_loss"] for s in seeds) / 3 for st in D.LONG_CHECKPOINTS}
        N[f"cmin_{k}"] = grp(min(means, key=means.get))
    # Shakespeare: lowest at 5,000 in every seed; Bible: 10,000 in two seeds, 8,000 in the third;
    # War of the Worlds: 750 in two seeds, 1,500 in the third (asserted so the text's counts hold)
    assert [N[f"cmin_s_seed{s}"] for s in seeds] == ["5,000"] * 3
    assert sorted(N[f"cmin_b_seed{s}"] for s in seeds) == ["10,000", "10,000", "8,000"]
    assert sorted(N[f"cmin_w_seed{s}"] for s in seeds) == ["1,500", "750", "750"]
    # War of the Worlds: seed-mean held-out loss from 750 to 2,000 steps, and a rise at every later
    # scoring step in every seed
    flat = [sum(curve[("war_of_the_worlds", s, st)]["heldout_loss"] for s in seeds) / 3 for st in (750, 1000, 1500, 2000)]
    N["w_flat_lo"], N["w_flat_hi"] = v(min(flat)), v(max(flat))
    # the same range as bounds that hold for the raw values (the text says "stays between")
    N["w_flat_lo_bound"], N["w_flat_hi_bound"] = down(min(flat)), up(max(flat))
    later = [st for st in D.LONG_CHECKPOINTS if st >= 2000]
    for s in seeds:
        for a, b in zip(later, later[1:]):
            assert curve[("war_of_the_worlds", s, b)]["heldout_loss"] > curve[("war_of_the_worlds", s, a)]["heldout_loss"]
    # the Bible's seed mean falls at every scoring step
    bm = [sum(curve[("bible", s, st)]["heldout_loss"] for s in seeds) / 3 for st in D.LONG_CHECKPOINTS]
    assert all(b < a for a, b in zip(bm, bm[1:]))
    # training loss falls at every scoring step, for every text and seed
    for t in TEXTS:
        for s in seeds:
            tr = [curve[(t, s, st)]["train_loss"] for st in D.LONG_CHECKPOINTS]
            assert all(b < a for a, b in zip(tr, tr[1:]))
    N["s_5k_10k"] = v(sum(curve[("shakespeare", s, 10000)]["heldout_loss"] - curve[("shakespeare", s, 5000)]["heldout_loss"] for s in seeds) / 3)
    # War of the Worlds: the three batch and context runs that see two or four times the baseline's tokens per
    # step (batch 64, contexts 128 and 256) have their lowest seed-mean held-out loss (over their scoring steps)
    # at more passes than the baseline shape's 750-step minimum, so they do not fit a reading in which passes
    # decide where training stops helping
    base_tps = D.BASELINE["batch_size"] * D.BASELINE["block_size"]
    fast = {}
    for run in ("batch_size=64", "block_size=128", "block_size=256"):
        ck = {}
        for u in units:
            if u["text"] == "war_of_the_worlds" and u["run"] == run:
                assert u["config"]["batch_size"] * u["config"]["block_size"] in (2 * base_tps, 4 * base_tps)
                for c in u["checkpoints"]:
                    ck.setdefault(c["step"], []).append(c)
        assert all(len(x) == 3 and len({c["passes"] for c in x}) == 1 for x in ck.values())
        low = min(ck, key=lambda s_: sum(c["heldout_loss"] for c in ck[s_]))
        fast[run] = (low, ck[low][0]["passes"])
    w_means = {s_: sum(curve[("war_of_the_worlds", s, s_)]["heldout_loss"] for s in seeds) for s_ in D.LONG_CHECKPOINTS}
    w_low = min(w_means, key=w_means.get)
    assert w_low == 750 and {r: x[0] for r, x in fast.items()} == {"batch_size=64": 1000, "block_size=128": 750,
                                                                   "block_size=256": 500}
    assert all(p_ > curve[("war_of_the_worlds", 0, w_low)]["passes"] for _, p_ in fast.values())
    N["fast_w_smin_lo"], N["fast_w_smin_hi"] = grp(min(x[0] for x in fast.values())), grp(max(x[0] for x in fast.values()))
    N["fast_w_pmin_lo"], N["fast_w_pmin_hi"] = dec(min(x[1] for x in fast.values()), 1), dec(max(x[1] for x in fast.values()), 1)

    # ------------------------------------------------------------ noise
    noise_csv = {(r["metric"], r["text"]): r for r in rows(TABLES / "noise.csv")}
    pooled = {}
    for mk, metric in METRICS.items():
        for t in TEXTS:
            sds = [sd(L(metric, t, row)) for row in range(1, 26)]
            p = math.sqrt(sum(x * x for x in sds) / 25)
            pooled[(metric, t)] = p
            c = noise_csv[(metric, t)]
            assert close(p, c["pooled_sd"]) and close(max(sds), c["max_sd"]) and close(2 * p, c["threshold_2sd"])
            imax = max(range(25), key=lambda i: sds[i]) + 1
            assert CONFIGS[imax - 1]["label"] == c["max_sd_config"]
            k = f"{mk}_{TAG[t]}"
            N[f"pool_{k}"] = v(p)
            N[f"thr_{k}"] = v(2 * p)
            N[f"maxsd_{k}"] = v(max(sds))
            N[f"maxsdcfg_{k}"] = CONFIGS[imax - 1]["label"]
            N[f"medsd_{k}"] = v(statistics.median(sds))
            N[f"basesd_{k}"] = v(sds[BASE - 1])
            N[f"poolx_{k}"] = v(math.sqrt(sum(x * x for i, x in enumerate(sds) if i != imax - 1) / 24))
            N[f"poolratio_{k}"] = dec(p / sds[BASE - 1], 1)
    hs = [pooled[("heldout", t)] for t in TEXTS]
    N["pool_lo"], N["pool_hi"] = v(min(hs)), v(max(hs))
    ratios = [pooled[("heldout", t)] / sd(L("heldout", t, BASE)) for t in TEXTS]
    N["poolratio_lo"], N["poolratio_hi"] = dec(min(ratios), 1), dec(max(ratios), 1)
    N["t_crit"] = dec(T975_DF2, 2)

    # ------------------------------------------------------------ sensitivity (asserted against sensitivity.csv)
    sens_csv = {(r["metric"], r["text"], r["param"]): r for r in rows(TABLES / "sensitivity.csv")}

    def sens(Mfun, t):
        """range, drop, best row, worst row for each parameter, from M(row)."""
        out = {}
        for p in PARAMS:
            vals = [Mfun(t, r) for r in SWEEP[p]]
            lo = min(vals)
            out[p] = {"range": max(vals) - lo, "drop": Mfun(t, BASE) - lo,
                      "best": SWEEP[p][vals.index(lo)], "worst": SWEEP[p][vals.index(max(vals))],
                      "margin": sorted(vals)[1] - lo}
        return out

    SENS = {}
    for mk, metric in METRICS.items():
        for t in TEXTS:
            k = TAG[t]
            pt = sens(lambda t_, r: M(metric, t_, r), t)
            per = [sens(lambda t_, r, s=s: L(metric, t_, r)[s], t) for s in seeds]
            SENS[(metric, t)] = pt
            order = sorted(PARAMS, key=lambda p: -pt[p]["range"])
            thr = 2 * pooled[(metric, t)]
            for p in PARAMS:
                c = sens_csv[(metric, t, p)]
                rr = [q[p]["range"] for q in per]
                n_vals = len(SWEEP[p])
                flatr = D2[n_vals] * pooled[(metric, t)] / math.sqrt(3)
                assert close(pt[p]["range"], c["range"]) and close(min(rr), c["range_seed_min"]) and close(max(rr), c["range_seed_max"])
                assert close(flatr, c["flat_sweep_range"]) and (pt[p]["range"] < 2 * flatr) == (c["near_flat"] == "True")
                assert close(pt[p]["drop"], c["drop_from_baseline"]) and close(pt[p]["margin"], c["best_margin"])
                assert (pt[p]["margin"] < thr) == (c["best_within_noise"] == "True")
                assert int(c["rank"]) == order.index(p) + 1
                assert float(c["best_value"]) == D.row_value(pt[p]["best"], p)
                assert float(c["worst_value"]) == D.row_value(pt[p]["worst"], p)
                q = f"{mk}_{k}_{PTAG[p]}"
                N[f"rg_{q}"] = v(pt[p]["range"])
                N[f"rglo_{q}"] = v(min(rr))
                N[f"rghi_{q}"] = v(max(rr))
                N[f"rk_{q}"] = str(order.index(p) + 1)
                N[f"fl_{q}"] = v(flatr)
                N[f"nf_{q}"] = "yes" if pt[p]["range"] < 2 * flatr else "no"
                N[f"bv_{q}"] = val(D.row_value(pt[p]["best"], p))
                N[f"wv_{q}"] = val(D.row_value(pt[p]["worst"], p))
                N[f"bm_{q}"] = v(pt[p]["margin"])
                N[f"wn_{q}"] = "yes" if pt[p]["margin"] < thr else "no"
                N[f"dr_{q}"] = v(pt[p]["drop"])
                # how many of the three seeds pick the seed-mean best value
                N[f"bvn_{q}"] = str(sum(per[s][p]["best"] == pt[p]["best"] for s in seeds))
                N[f"wvn_{q}"] = str(sum(per[s][p]["worst"] == pt[p]["worst"] for s in seeds))
            # the ranking with neighbors closer than twice the pooled SD joined (analyze.py's rule)
            parts = [PNAME[order[0]].lower()]
            for a, b in zip(order, order[1:]):
                parts.append((r" $\approx$ " if pt[a]["range"] - pt[b]["range"] < thr else " $>$ ") + PNAME[b].lower())
            N[f"rank_{mk}_{k}"] = "".join(parts)
            N[f"rankc_{mk}_{k}"] = "".join(parts).replace(r" $\approx$ ", " ≈ ").replace(" $>$ ", " > ")
            nflat = [PNAME[p].lower() for p in PARAMS if pt[p]["range"] < 2 * D2[len(SWEEP[p])] * pooled[(metric, t)] / math.sqrt(3)]
            N[f"nflat_{mk}_{k}"] = str(len(nflat))
    # counts used in the text: text-seed pairs where a value has the lowest loss in its sweep
    def per_seed_best(metric, p, value):
        n = 0
        for t in TEXTS:
            for s in seeds:
                vals = {r: L(metric, t, r)[s] for r in SWEEP[p]}
                n += D.row_value(min(vals, key=vals.get), p) == value
        return n
    N["lr001_seedwins"] = str(per_seed_best("heldout", "learning_rate", 1e-3))
    N["cx64_seedwins"] = str(per_seed_best("heldout", "block_size", 64))
    N["hd8_seedwins"] = str(per_seed_best("heldout", "n_head", 8))
    N["bt64_seedwins"] = str(per_seed_best("heldout", "batch_size", 64))
    N["ly1_seedworst"] = str(sum(max(SWEEP["n_layer"], key=lambda r: L("heldout", t, r)[s]) == ROW["n_layer=1"]
                                 for t in TEXTS for s in seeds))
    N["hd1_seedworst"] = str(sum(max(SWEEP["n_head"], key=lambda r: L("heldout", t, r)[s]) == ROW["n_head=1"]
                                 for t in TEXTS for s in seeds))
    # Shakespeare's one seed where 0.003 beats 0.001
    exc = [(t, s) for t in TEXTS for s in seeds
           if L("heldout", t, ROW["learning_rate=0.003"])[s] < L("heldout", t, BASE)[s]]
    assert exc == [("shakespeare", 1)]
    N["lr_exc_seed"] = str(exc[0][1])
    N["lr_exc_003"] = v(L("heldout", "shakespeare", ROW["learning_rate=0.003"])[1])
    N["lr_exc_001"] = v(L("heldout", "shakespeare", BASE)[1])
    # layers 4, 6, and 8 within this of each other; heads 4 and 8 within this (native, every text)
    ly = max(max(M("heldout", t, r) for r in (BASE, ROW["n_layer=6"], ROW["n_layer=8"])) -
             min(M("heldout", t, r) for r in (BASE, ROW["n_layer=6"], ROW["n_layer=8"])) for t in TEXTS)
    hd = max(abs(M("heldout", t, BASE) - M("heldout", t, ROW["n_head=8"])) for t in TEXTS)
    N["ly468_max"] = v(ly)
    N["hd48_max"] = v(hd)
    # "within" is a bound: rounded up so it holds for the raw values (0.03895 and 0.02749)
    N["ly468_bound"], N["hd48_bound"] = up(ly), up(hd)
    # fixed-context against native held-out loss along the 10,000-step curve (seed means), largest gap per text
    fx = {t: max(abs(sum(curve[(t, s, st)]["fixed_context_loss"] - curve[(t, s, st)]["heldout_loss"] for s in seeds) / 3)
                 for st in D.LONG_CHECKPOINTS) for t in TEXTS}
    N["fxgap_w"] = v(fx["war_of_the_worlds"])
    N["fxgap_sb_bound"] = up(max(fx["shakespeare"], fx["bible"]))
    assert fx["war_of_the_worlds"] > max(fx["shakespeare"], fx["bible"])
    wgap = {st: abs(sum(curve[("war_of_the_worlds", s, st)]["fixed_context_loss"]
                        - curve[("war_of_the_worlds", s, st)]["heldout_loss"] for s in seeds)) for st in D.LONG_CHECKPOINTS}
    assert max(wgap, key=wgap.get) == 10000                  # the text says the largest gap is at 10,000 steps
    # held-out minus training: 8 layers against 4 layers, largest difference over texts
    N["gap_ly8_max"] = v(max(abs((M("heldout", t, ROW["n_layer=8"]) - M("train", t, ROW["n_layer=8"]))
                                 - (M("heldout", t, BASE) - M("train", t, BASE))) for t in TEXTS))
    # parameters ranking in the bottom three and the top three on every text
    top3 = set(PARAMS)
    bot3 = set(PARAMS)
    for t in TEXTS:
        order = sorted(PARAMS, key=lambda p: -SENS[("heldout", t)][p]["range"])
        top3 &= set(order[:3])
        bot3 &= set(order[-3:])
    assert top3 == {"max_iters", "n_embd", "learning_rate"} and bot3 == {"n_head", "block_size"}

    # ------------------------------------------------------------ named contrasts (asserted against contrasts.csv)
    con_csv = {(r["metric"], r["text"], r["contrast"]): r for r in rows(TABLES / "contrasts.csv")}
    n_excl = {"h": 0, "f": 0}
    for mk, metric in METRICS.items():
        for t in TEXTS:
            for name, a, b in CONTRASTS + POSTHOC:
                d = [x - y for x, y in zip(L(metric, t, ROW[a]), L(metric, t, ROW[b]))]
                m, lo, hi = paired_t(d)
                key = f"k_{mk}_{TAG[t]}_{name}"
                if (name, a, b) in CONTRASTS:
                    c = con_csv[(metric, t, f"{a} minus {b}")]
                    assert close(m, c["mean_difference"]) and close(lo, c["t_lo"]) and close(hi, c["t_hi"])
                    assert (lo > 0 or hi < 0) == (c["excludes_zero"] == "True")
                    n_excl[mk] += lo > 0 or hi < 0
                N[key] = sg(m)
                N[key + "_lo"] = sg(lo)
                N[key + "_hi"] = sg(hi)
                N[key + "_x"] = "yes" if (lo > 0 or hi < 0) else "no"
                N[key + "_abs"] = v(abs(m))
    N["n_contrasts"] = str(len(CONTRASTS))
    N["n_intervals"] = str(len(CONTRASTS) * 3 * 2)
    N["n_excl_h"], N["n_excl_f"] = str(n_excl["h"]), str(n_excl["f"])
    N["n_contrast_cells"] = str(len(CONTRASTS) * 3)
    # 5,000 steps against 10,000 on Shakespeare, as a seed-mean difference
    N["s_it5k_minus_10k"] = sg(M("heldout", "shakespeare", ROW["max_iters=10000"]) - M("heldout", "shakespeare", ROW["max_iters=5000"]))

    # ------------------------------------------------------------ rank agreement (asserted against rank_agreement.csv)
    ra_csv = {}
    for r in rows(TABLES / "rank_agreement.csv"):
        ra_csv[(r["metric"], r["parameters"], r["texts"], r["statistic"])] = r

    def rng_vec(metric, t, cols, seed=None):
        f = (lambda r: M(metric, t, r)) if seed is None else (lambda r: L(metric, t, r)[seed])
        vals = [max(f(r) for r in SWEEP[p]) - min(f(r) for r in SWEEP[p]) for p in PARAMS]
        return vals[cols]

    for mk, metric in METRICS.items():
        for lab, cols in (("7", slice(None)), ("6", slice(1, None))):
            for a, b in PAIRS:
                names = f"{TEXTS[a]} vs {TEXTS[b]}"
                for stat, fn, sname in (("tau", tau_b, "Kendall tau-b"), ("rho", spearman, "Spearman rho")):
                    pt = fn(rng_vec(metric, TEXTS[a], cols), rng_vec(metric, TEXTS[b], cols))
                    per = [fn(rng_vec(metric, TEXTS[a], cols, s), rng_vec(metric, TEXTS[b], cols, s)) for s in seeds]
                    c = ra_csv[(metric, lab, names, sname)]
                    assert close(pt, c["value"]) and close(min(per), c["seed_min"]) and close(max(per), c["seed_max"])
                    key = f"{stat}_{mk}{lab}_{PAIRTAG[(a, b)]}"
                    N[key], N[key + "_lo"], N[key + "_hi"] = v(pt), v(min(per)), v(max(per))
            W = kendall_w([rng_vec(metric, t, cols) for t in TEXTS])
            Wp = [kendall_w([rng_vec(metric, t, cols, s) for t in TEXTS]) for s in seeds]
            c = ra_csv[(metric, lab, "all three", "Kendall W")]
            assert close(W, c["value"]) and close(min(Wp), c["seed_min"]) and close(max(Wp), c["seed_max"])
            N[f"W_{mk}{lab}"], N[f"W_{mk}{lab}_lo"], N[f"W_{mk}{lab}_hi"] = v(W), v(min(Wp)), v(max(Wp))
    # The same W on the rerun's own training loss (same runs and seeds; analyze.py has no table for
    # it): training length ranks first there on every text, for the seed means and in every seed,
    # and third on Shakespeare and the Bible on held-out loss (the text says so)
    Wt = kendall_w([rng_vec("train", t, slice(None)) for t in TEXTS])
    Wtp = [kendall_w([rng_vec("train", t, slice(None), s) for t in TEXTS]) for s in seeds]
    N["W_tr7"], N["W_tr7_lo"], N["W_tr7_hi"] = v(Wt), v(min(Wtp)), v(max(Wtp))
    for t in TEXTS:
        for s in [None] + seeds:
            r = rng_vec("train", t, slice(None), s)
            assert r.index(max(r)) == PARAMS.index("max_iters"), (t, s)
    assert [N[f"rk_h_{TAG[t]}_it"] for t in TEXTS] == ["3", "3", "1"]
    N["n_param_pairs"] = str(len(list(combinations(PARAMS, 2))))
    po_csv = {(r["metric"], r["param_a"], r["param_b"]): r for r in rows(TABLES / "pair_order.csv")}
    for mk, metric in METRICS.items():
        same = seedsame = 0
        for i, j in combinations(range(7), 2):
            sig = [(rng_vec(metric, t, slice(None))[i] > rng_vec(metric, t, slice(None))[j]) -
                   (rng_vec(metric, t, slice(None))[i] < rng_vec(metric, t, slice(None))[j]) for t in TEXTS]
            sm = abs(sum(sig)) == 3
            ss = sum(abs(sum((rng_vec(metric, t, slice(None), s)[i] > rng_vec(metric, t, slice(None), s)[j]) -
                             (rng_vec(metric, t, slice(None), s)[i] < rng_vec(metric, t, slice(None), s)[j])
                             for t in TEXTS)) == 3 for s in seeds)
            c = po_csv[(metric, PARAMS[i], PARAMS[j])]
            assert sm == (c["same_order_all_texts"] == "True") and ss == int(c["seeds_same_order_all_texts"])
            same += sm
            seedsame += ss == 3
        N[f"po_same_{mk}"], N[f"po_seed_{mk}"] = str(same), str(seedsame)

    # ------------------------------------------------------------ configuration transfer and regret
    tf_csv = {(r["metric"], r["texts"]): r for r in rows(TABLES / "transfer.csv")}
    for mk, metric in METRICS.items():
        for a, b in PAIRS:
            x = [M(metric, TEXTS[a], r) for r in range(1, 26)]
            y = [M(metric, TEXTS[b], r) for r in range(1, 26)]
            per = [spearman([L(metric, TEXTS[a], r)[s] for r in range(1, 26)],
                            [L(metric, TEXTS[b], r)[s] for r in range(1, 26)]) for s in seeds]
            rho = spearman(x, y)
            c = tf_csv[(metric, f"{TEXTS[a]} vs {TEXTS[b]}")]
            assert close(rho, c["spearman_rho_25"]) and close(min(per), c["seed_min"]) and close(max(per), c["seed_max"])
            key = f"tf_{mk}_{PAIRTAG[(a, b)]}"
            N[key], N[key + "_lo"], N[key + "_hi"] = v(rho), v(min(per)), v(max(per))
    # the same correlations without the four iteration settings other than the baseline
    noit = [r for r in range(1, 26) if not (CONFIGS[r - 1]["param"] == "max_iters" and r != BASE)]
    assert len(noit) == 21
    N["n_noit"] = str(len(noit))
    for a, b in PAIRS:
        N[f"tfx_h_{PAIRTAG[(a, b)]}"] = v(spearman([M("heldout", TEXTS[a], r) for r in noit],
                                                   [M("heldout", TEXTS[b], r) for r in noit]))
    reg_csv = {(r["metric"], r["param"], r["best_on"], r["used_on"]): r for r in rows(TABLES / "regret.csv")}
    zero_params = []
    for p in PARAMS:
        regs = []
        for a in TEXTS:
            for b in TEXTS:
                if a == b:
                    continue
                pick = SENS[("heldout", a)][p]["best"]
                g = M("heldout", b, pick) - M("heldout", b, SENS[("heldout", b)][p]["best"])
                assert close(g, reg_csv[("heldout", p, a, b)]["regret"])
                N[f"reg_{PTAG[p]}_{TAG[a]}{TAG[b]}"] = v(g)
                regs.append(g)
        if max(regs) == 0:
            zero_params.append(p)
    assert zero_params == ["n_head", "batch_size", "block_size", "learning_rate"]
    N["n_zero_regret"] = str(len(zero_params))

    # ------------------------------------------------------------ matched tokens (asserted against matched_tokens.csv)
    mt_csv = {(r["metric"], r["text"], r["label"]): r for r in rows(TABLES / "matched_tokens.csv")}
    more_steps_wins = {"h": 0, "f": 0}
    bt_count = [0, 0]                                       # batch runs: comparisons, more-steps wins
    exceptions = []
    n_mt = 0
    for mk, metric in METRICS.items():
        for t in TEXTS:
            for p in ("batch_size", "block_size"):
                for r in SWEEP[p]:
                    if r == BASE:
                        continue
                    tokens = cell[("tokens", t, r)][0]
                    step = tokens // (D.BASELINE["batch_size"] * D.BASELINE["block_size"])
                    assert step in D.LONG_CHECKPOINTS
                    col = "heldout_loss" if metric == "heldout" else "fixed_context_loss"
                    base = sum(curve[(t, s, step)][col] for s in seeds) / 3
                    diff = M(metric, t, r) - base
                    c = mt_csv[(metric, t, CONFIGS[r - 1]["label"])]
                    assert close(diff, c["difference"]) and int(c["baseline_shape_step"]) == step
                    lab = f"{PTAG[p]}{D.row_value(r, p)}"
                    N[f"mt_{mk}_{TAG[t]}_{lab}"] = sg(diff)
                    N[f"mta_{mk}_{TAG[t]}_{lab}"] = v(abs(diff))
                    N[f"mtstep_{lab}"] = grp(step)
                    N[f"mttok_{lab}"] = dec(tokens / 1e6, 2)
                    N[f"mtpass_{TAG[t]}_{lab}"] = dec(cell[("passes", t, r)][0], 1)
                    # the run with more optimizer steps: the sweep run (1,000 steps) when step < 1,000
                    sweep_more = 1000 > step
                    more_steps_wins[mk] += (diff < 0) == sweep_more
                    if mk == "h" and p == "batch_size":
                        bt_count[0] += 1
                        bt_count[1] += (diff < 0) == sweep_more
                    if mk == "h" and (diff < 0) != sweep_more:
                        exceptions.append((t, lab))
                    n_mt += mk == "h"
    N["mt_n"] = str(n_mt)
    # the native exceptions: The War of the Worlds, against the baseline shape at 2,000 and 4,000 steps
    assert exceptions == [("war_of_the_worlds", "bt64"), ("war_of_the_worlds", "cx256")], exceptions
    N["mt_more_h"], N["mt_more_f"] = str(more_steps_wins["h"]), str(more_steps_wins["f"])
    # the batch runs alone (the other half of the comparisons are context runs)
    N["mt_n_bt"], N["mt_more_h_bt"] = str(bt_count[0]), str(bt_count[1])
    assert bt_count == [9, 8]

    # ------------------------------------------------------------ the March study (training-batch loss)
    def march_sens(t, with_base):
        out = {}
        for p in PARAMS:
            rs = SWEEP[p] if with_base else [c["row"] for c in CONFIGS if c["param"] == p]
            vals = {r: march[(t, r)] for r in rs}
            out[p] = {"range": max(vals.values()) - min(vals.values()), "best": min(vals, key=vals.get)}
        return out
    for t in TEXTS:
        k = TAG[t]
        wb, nb = march_sens(t, True), march_sens(t, False)
        for p in PARAMS:
            c = sens_csv[("heldout", t, p)]
            assert close(wb[p]["range"], c["march_range_baseline_counted"])
            N[f"mr_{k}_{PTAG[p]}"] = v(wb[p]["range"])
            N[f"mrx_{k}_{PTAG[p]}"] = v(nb[p]["range"])
            N[f"mbv_{k}_{PTAG[p]}"] = val(D.row_value(wb[p]["best"], p))
            N[f"mbvx_{k}_{PTAG[p]}"] = val(D.row_value(nb[p]["best"], p))
        order = sorted(PARAMS, key=lambda p: -wb[p]["range"])
        N[f"mrk_{k}"] = ", ".join(PNAME[p].lower() for p in order[:3])
        assert order[0] == "max_iters"
    # Without the baseline, 0.003 has the lowest March loss on all three texts; with it, only on
    # The War of the Worlds
    assert all(N[f"mbvx_{TAG[t]}_lr"] == "0.003" for t in TEXTS)
    assert [N[f"mbv_{TAG[t]}_lr"] for t in TEXTS] == ["0.001", "0.001", "0.003"]
    N["m_lr_w_margin"] = v(march[("war_of_the_worlds", BASE)] - march[("war_of_the_worlds", ROW["learning_rate=0.003"])])
    mt = []                                                 # raw tau_b without the baseline, per pair of texts
    for a, b in PAIRS:
        for lab, wbase in (("", True), ("x", False)):
            x = [march_sens(TEXTS[a], wbase)[p]["range"] for p in PARAMS]
            y = [march_sens(TEXTS[b], wbase)[p]["range"] for p in PARAMS]
            N[f"mtau{lab}_{PAIRTAG[(a, b)]}"] = v(tau_b(x, y))
            if lab == "x":
                mt.append(tau_b(x, y))
    # from the raw values (rounding the printed strings first gave 0.905 for a raw 19/21 = 0.90476)
    N["mtaux_min"] = dec(min(mt), 3)
    N["mtaux_min_bound"] = down(min(mt))                    # "at least": rounded down
    m_time = {t: sum(float(r["training_time"]) for r in rows(MARCH / f"{t}.csv")) for t in TEXTS}
    N["m_time_min"] = dec(sum(m_time.values()) / 60, 1)
    # The War of the Worlds at 10,000 steps: passes over the whole text in March (it trained on all of it)
    N["m_pass_w_10k"] = dec(10000 * 32 * 64 / D.TEXTS["war_of_the_worlds"][1], 0)
    N["m_pass_s_10k"] = dec(10000 * 32 * 64 / D.TEXTS["shakespeare"][1], 0)
    # March gaps the original ranking rested on (baseline left out): learning rate over embedding on
    # Shakespeare, and embedding over learning rate on the Bible
    N["m_gap_s_lr_em"] = v(abs(march_sens("shakespeare", False)["learning_rate"]["range"] - march_sens("shakespeare", False)["n_embd"]["range"]))
    N["m_gap_b_lr_em"] = v(abs(march_sens("bible", False)["learning_rate"]["range"] - march_sens("bible", False)["n_embd"]["range"]))
    rep = {t: [float(r["repetition_rate"]) for r in rows(MARCH / f"{t}.csv")] for t in TEXTS}
    assert all(x == 0.0 for xs in rep.values() for x in xs)

    # ------------------------------------------------------------ samples: longest verbatim word run
    def longest_run(sample, text_norm, skip):
        w = sample.split()[skip:]
        best = 0
        for i in range(len(w)):
            j = i + best + 1
            while j <= len(w) and (" " + " ".join(w[i:j]) + " ") in text_norm:
                best = j - i
                j += 1
        return best
    prompt_words = len(D.PROMPT.split())
    for t in TEXTS:
        txt = open(D.TEXTS_DIR + "/" + D.TEXTS[t][0], encoding="utf-8").read()
        norm = " " + " ".join(txt.split()) + " "
        for step in (1000, 10000):
            runs_ = []
            for s in seeds:
                u = json.load(open(UNITS / t / f"seed{s}" / f"{D.LONG_RUN}.json"))
                smp = u["samples"][str(step)]["text"]
                assert smp.startswith(D.PROMPT)
                runs_.append(longest_run(smp, norm, prompt_words))
            N[f"verb_{TAG[t]}_{step}"] = str(max(runs_))
            N[f"verblo_{TAG[t]}_{step}"] = str(min(runs_))
    vb = [int(N[f"verb_{TAG[t]}_10000"]) for t in TEXTS]
    N["verb_max_10k"] = str(max(vb))
    N["sample_tokens"] = str(D.SAMPLE_TOKENS)

    # ------------------------------------------------------------ March against held-out, per configuration
    above = {t: sum(M("heldout", t, r) > march[(t, r)] for r in range(1, 26)) for t in TEXTS}
    N["above_s"], N["above_b"], N["above_w"] = (str(above[t]) for t in TEXTS)
    N["above_sw"] = str(above["shakespeare"] + above["war_of_the_worlds"])
    N["n_sw_configs"] = str(2 * len(CONFIGS))
    below = [CONFIGS[r - 1]["label"] for t in ("shakespeare", "war_of_the_worlds") for r in range(1, 26)
             if M("heldout", t, r) <= march[(t, r)]]
    N["below_sw"] = "; ".join(below) if below else "none"
    N["w_10k_march_minus_train"] = v(march[("war_of_the_worlds", 5)] - M("train", "war_of_the_worlds", 5))

    # ------------------------------------------------------------ headline ranges used in prose
    em512 = [M("heldout", t, ROW["n_embd=512"]) - M("heldout", t, BASE) for t in TEXTS]
    N["em512_lo"], N["em512_hi"] = v(min(em512)), v(max(em512))
    return (N,)


# ---------------------------------------------------------------- tables

def tex_row(cells):
    return " & ".join(cells) + r" \\"


def tables(N):
    T = {}
    starts = {"s": r"\emph{The Taming of the Shrew}, Act 2: Petruchio's ``Women are made to bear''",
              "b": r"Acts 22:24 (mid-verse), then 22:25: ``And as they bound him with thongs''",
              "w": r"Book 2, ch.~8, ``Dead London'', mid-sentence: ``the black dust, alive, but''"}
    lines = [r"\begin{tabular}{@{}l r r r r p{0.36\linewidth}@{}}", r"\toprule",
             tex_row(["Text", "Tokens", "Training", "Held-out", "Unseen", "Held-out part starts"]), r"\midrule"]
    for k, name in (("s", "Tiny Shakespeare"), ("b", "King James Bible"), ("w", "The War of the Worlds")):
        lines.append(tex_row([name, N[f"tok_{k}"], N[f"ntr_{k}"], N[f"nho_{k}"],
                              f"{N[f'unseen_{k}']} of {N[f'types_{k}']}", starts[k]]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_texts.tex"] = "\n".join(lines) + "\n"

    lines = [r"\begin{tabular}{@{}l l l@{}}", r"\toprule",
             tex_row(["Parameter", "Values (baseline bold)", "Params (M)"]), r"\midrule"]
    pm = {"max_iters": "7.2 for all", "n_layer": None, "n_head": "7.2 for all",
          "n_embd": None, "batch_size": "7.2 for all", "block_size": None,
          "learning_rate": "7.2 for all"}
    for p in PARAMS:
        vals = []
        for x in D.SWEEPS[p]:
            s = val(x)
            vals.append(r"\textbf{" + s + "}" if x == D.BASELINE[p] else s)
        if pm[p] is None:
            cnt = []
            for x in D.SWEEPS[p]:
                g = dict(D.BASELINE, **{p: x})
                n = D.VOCAB_SIZE * g["n_embd"] + g["block_size"] * g["n_embd"] + 12 * g["n_layer"] * g["n_embd"] ** 2
                cnt.append(dec(n / 1e6, 2))
            counts = ", ".join(cnt)
        else:
            counts = pm[p].replace("7.2", N["p_base_m2"])
        lines.append(tex_row([PNAME[p], ", ".join(vals), counts]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_design.tex"] = "\\setlength{\\tabcolsep}{1.5pt}\n" + "\n".join(lines) + "\n"

    lines = [r"\begin{tabular}{@{}l r l r l r l@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{Shakespeare} & \multicolumn{2}{c}{Bible} & \multicolumn{2}{c@{}}{War of the Worlds} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
             tex_row(["Parameter", "Range", "Best", "Range", "Best", "Range", "Best"]), r"\midrule"]
    for p in PARAMS:
        cells = [PNAME[p]]
        for k in ("s", "b", "w"):
            q = f"h_{k}_{PTAG[p]}"
            mark = r"$^{\dagger}$" if N[f"nf_{q}"] == "yes" else ""
            star = r"$^{*}$" if N[f"wn_{q}"] == "yes" else ""
            cells += [f"{N['rg_' + q]}{mark} ({N['rk_' + q]})", N["bv_" + q] + star]
        lines.append(tex_row(cells))
    lines += [r"\midrule", tex_row(["Pooled SD", N["pool_h_s"], "", N["pool_h_b"], "", N["pool_h_w"], ""]),
              r"\bottomrule", r"\end{tabular}"]
    T["table_sens.tex"] = "\\setlength{\\tabcolsep}{2.2pt}\n" + "\n".join(lines) + "\n"

    names = {"lr3": "Learning rate 0.003 $-$ 0.001", "em256": "Embedding 256 $-$ 128",
             "em512": "Embedding 512 $-$ 128", "it2k": "2,000 $-$ 1,000 steps",
             "it10k": "10,000 $-$ 1,000 steps", "bt64": "Batch 64 $-$ 32", "cx256": "Context 256 $-$ 32"}
    lines = [r"\begin{tabular}{@{}l l l l l@{}}", r"\toprule",
             tex_row(["Contrast", "Score", "Tiny Shakespeare", "King James Bible", "War of the Worlds"]), r"\midrule"]
    for name, _, _ in CONTRASTS:
        for mk, sc in (("h", "native"), ("f", "fixed")):
            cells = [names[name] if mk == "h" else "", sc]
            for k in ("s", "b", "w"):
                key = f"k_{mk}_{k}_{name}"
                s = f"{N[key]} [{N[key + '_lo']}, {N[key + '_hi']}]"
                cells.append(r"\textbf{" + s + "}" if N[key + "_x"] == "yes" else s)
            lines.append(tex_row(cells))
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_contrasts.tex"] = "\n".join(lines) + "\n"

    lines = [r"\begin{tabular}{@{}l r r r r r r r@{}}", r"\toprule",
             r" & & \multicolumn{3}{c}{Native} & \multicolumn{3}{c@{}}{Fixed context} \\",
             r"\cmidrule(lr){3-5}\cmidrule(l){6-8}",
             tex_row(["Run", "Step", "S", "B", "W", "S", "B", "W"]), r"\midrule"]
    for lab, nm in (("bt8", "Batch 8"), ("bt16", "Batch 16"), ("bt64", "Batch 64"),
                    ("cx32", "Context 32"), ("cx128", "Context 128"), ("cx256", "Context 256")):
        lines.append(tex_row([nm, N[f"mtstep_{lab}"]] + [N[f"mt_h_{k}_{lab}"] for k in ("s", "b", "w")]
                             + [N[f"mt_f_{k}_{lab}"] for k in ("s", "b", "w")]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_tokens.tex"] = "\\setlength{\\tabcolsep}{3pt}\n" + "\n".join(lines) + "\n"
    return T


def main():
    N = compute()[0]
    T = tables(N)
    lines = ["% Generated by make_numbers.py. Do not edit."]
    for k in sorted(N):
        name = "".join(c for c in k if c.isalnum() or c == "_")
        lines.append(f"\\expandafter\\def\\csname n@{name}\\endcsname{{{N[k]}}}")
    lines.append("\\newcommand{\\N}[1]{\\csname n@#1\\endcsname}")
    (PAPER / "numbers.tex").write_text("\n".join(lines) + "\n")
    for fn, t in T.items():
        (PAPER / fn).write_text(t)


if __name__ == "__main__":
    main()
