# make_numbers.py
# Writes the numbers and tables used by main.tex from the committed result files, so that the
# numbers in the paper are not typed by hand. Exceptions are listed in the paper's
# "Reproducing the results" section: the second implementation's values (SECOND below), and the
# training settings of the learning-rate schedules (the schedule constants below), which come from the code.
#
# Inputs (relative to the project folder):
#   results/exp1_20260123_100554/                 Experiment 1 summary and per-batch logs
#   results/exp2_20260123_105916/                 Experiment 2 epoch summary and per-batch log
#   results/exp3_20260123_175305/                 Experiment 3 summary (16 runs)
#
# Outputs (in paper/):
#   numbers.tex          one macro per number, used in the text as \N{key}
#   table_exp1.tex, table_exp2.tex, table_exp3.tex, table_second.tex
#
# Usage (from the project folder):
#     python paper/make_numbers.py

import ast
import csv
import math
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
from scipy import stats

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
R1 = ROOT / "results/exp1_20260123_100554"
R2 = ROOT / "results/exp2_20260123_105916"
R3 = ROOT / "results/exp3_20260123_175305"

# Learning-rate schedules of Experiment 3, from scripts/kamp_hw4_3.py (stepped after every batch).
BATCHES = 938          # one epoch of 60,000 images at batch size 64
STEP_EVERY = 234
EXP_GAMMA = 0.99
LINEAR_END = 0.1

# The second implementation's end-of-training test MSE. These values come from saved models that
# are not in this repository; they are typed from a re-evaluation of those models. Five identical one-epoch runs
# (the replicates), then eleven changed runs.
SECOND_REPS = {"exp1_b64": 0.021906, "exp2_e1": 0.024826, "exp3_base": 0.024119,
               "eval50": 0.023468, "eval200": 0.023612}
SECOND_RUNS = [  # label, end-of-training test MSE
    ("Batch size 128", 0.026813), ("Batch size 256", 0.029400), ("Sigmoid output", 0.017876),
    ("Latent size 2", 0.047130), ("Latent size 16", 0.016744), ("Step schedule", 0.024831),
    ("Exponential schedule", 0.029706), ("Cosine schedule", 0.025269),
    ("Linear warmup", 0.024208), ("Shallow model", 0.025816), ("Wider ``deep'' model", 0.024462),
]
SECOND_KEYS = ["b128", "b256", "sig", "lat2", "lat16", "step", "exp", "cos", "lin", "shallow", "wide"]
SECOND_EPOCHS = [0.024826, 0.022332, 0.020429]  # Experiment 2 epochs 1 to 3, same source


def dec(x, places):
    # Round half up from the shortest decimal form of the value.
    q = Decimal(1).scaleb(-places)
    return str(Decimal(repr(round(float(x), 9))).quantize(q, rounding=ROUND_HALF_UP))


def pct(x, places=1):
    return dec(100 * x, places)


def signed_pct(x):
    s = dec(100 * x, 1)
    return "$-$" + s[1:] if s.startswith("-") else "+" + s


def thousands(n):
    return f"{int(n):,}"


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def tail_mean(rows, n=100):
    return float(np.mean([float(r["loss"]) for r in rows[-n:]]))


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def pfmt(p):
    return "$<$0.0001" if p < 0.0001 else (dec(p, 4) if p < 0.01 else dec(p, 3))


def compute():
    N = {}

    # ---- Experiment 1
    e1 = {int(r["batch_size"]): r for r in read(next(R1.glob("experiment1_results_*.csv")))}
    base = e1[64]
    for bs, r in e1.items():
        rows = read(next((R1 / f"batch_{bs}").glob("training_log_*.csv")))
        N[f"e1_mse_{bs}"] = dec(float(r["eval_loss"]), 4)
        N[f"e1_upd_{bs}"] = thousands(r["num_updates"])
        N[f"e1_time_{bs}"] = dec(float(r["train_time"]), 0)
        N[f"e1_l100_{bs}"] = dec(tail_mean(rows), 4)
        N[f"e1_ms_{bs}"] = dec(1000 * float(r["train_time"]) / 60000, 1)
    for bs in (128, 256):
        N[f"e1_rise_{bs}"] = pct(float(e1[bs]["eval_loss"]) / float(base["eval_loss"]) - 1)
        N[f"e1_save_{bs}"] = pct(1 - float(e1[bs]["train_time"]) / float(base["train_time"]))
    ms = [1000 * float(r["train_time"]) / 60000 for r in e1.values()]
    N["e1_ms_min"], N["e1_ms_max"] = dec(min(ms), 1), dec(max(ms), 1)

    # ---- Experiment 2
    ep = read(next(R2.glob("epoch_results_*.csv")))
    log = read(next(R2.glob("training_log_*.csv")))
    for r in ep:
        e = int(r["epoch"])
        rows = [x for x in log if int(x["epoch"]) == e]
        l100 = tail_mean(rows)
        N[f"e2_mse_{e}"] = dec(float(r["eval_loss"]), 4)
        N[f"e2_l100_{e}"] = dec(l100, 4)
        N[f"e2_mean_{e}"] = dec(float(r["avg_train_loss"]), 4)
        N[f"e2_time_{e}"] = dec(float(r["epoch_time"]), 0)
        N[f"e2_cum_{e}"] = thousands(round(float(r["total_time"])))
        N[f"e2_gap100_{e}"] = dec(l100 - float(r["eval_loss"]), 4)
        N[f"e2_gapmean_{e}"] = dec(float(r["avg_train_loss"]) - float(r["eval_loss"]), 4)
        N[f"e2_min_{e}"] = dec(float(r["epoch_time"]) / 60, 1)
    m = [float(r["eval_loss"]) for r in ep]
    N["e2_fall_12"] = pct(1 - m[1] / m[0])
    N["e2_fall_23"] = pct(1 - m[2] / m[1])
    N["e2_fall_13"] = pct(1 - m[2] / m[0])
    N["e2_total_min"] = dec(float(ep[-1]["total_time"]) / 60, 1)
    first = [float(x["loss"]) for x in log if int(x["epoch"]) == 1]
    N["e2_first_batch"] = dec(first[0], 2)
    N["e2_first100"] = dec(float(np.mean(first[:100])), 4)
    N["e2_min_lo"] = dec(min(float(r["epoch_time"]) for r in ep) / 60, 1)
    N["e2_min_hi"] = dec(max(float(r["epoch_time"]) for r in ep) / 60, 1)
    # Experiment 1 at batch size 64 and Experiment 2's first epoch are the same setting.
    d = abs(float(e1[64]["eval_loss"]) - m[0])
    N["pair_diff"] = dec(d, 4)
    N["pair_pct"] = pct(d / min(float(e1[64]["eval_loss"]), m[0]))

    # ---- Experiment 3
    runs = {}
    for r in read(next(R3.glob("experiment3_results_*.csv"))):
        runs[r["experiment"]] = dict(train=float(r["final_train_loss"]), mse=float(r["final_eval_loss"]),
                                     time=float(r["time_seconds"]), config=ast.literal_eval(r["config"]))
    std_params = runs["depth_standard"]["config"]["n_params"]
    for k, v in runs.items():
        v["params"] = v["config"].get("n_params", std_params)
    reps = ["latent_16", "activation_none", "lr_none", "depth_standard",
            "eval_interval_50", "eval_interval_100", "eval_interval_200"]
    rv = np.array([runs[k]["mse"] for k in reps])
    rmean, rsd = float(rv.mean()), float(rv.std(ddof=1))
    N["rep_n"] = str(len(reps))
    N["rep_mean"] = dec(rmean, 4)
    N["rep_lo"], N["rep_hi"] = dec(rv.min(), 4), dec(rv.max(), 4)
    N["rep_range"] = dec(rv.max() - rv.min(), 4)
    N["rep_sd"] = dec(rsd, 5)
    N["rep_sd_pct"] = dec(100 * rsd / rmean, 1)
    N["rep_train_lo"] = dec(min(runs[k]["train"] for k in reps), 4)
    N["rep_train_hi"] = dec(max(runs[k]["train"] for k in reps), 4)
    for k, v in runs.items():
        N[f"x3_{k}_mse"] = dec(v["mse"], 4)
        N[f"x3_{k}_time"] = dec(v["time"], 0)
        N[f"x3_{k}_vs"] = pct(abs(v["mse"] / rmean - 1))
    N["x3_std_vs_mean"] = pct(runs["depth_standard"]["mse"] / rmean - 1)
    # Nine changed runs against the replicates: t on 6 degrees of freedom, Holm over nine.
    changed = ["activation_sigmoid", "latent_2", "latent_8", "lr_step", "lr_exponential", "lr_cosine",
               "lr_linear", "depth_shallow", "depth_deep"]
    n = len(reps)
    tt = {k: (runs[k]["mse"] - rmean) / (rsd * math.sqrt(1 + 1 / n)) for k in changed}
    pp = np.array([2 * stats.t.sf(abs(tt[k]), n - 1) for k in changed])
    adj = holm(pp)
    for k, p, a in zip(changed, pp, adj):
        N[f"t_{k}"] = ("-" if tt[k] < 0 else "") + dec(abs(tt[k]), 1)   # signed; used inside math
        N[f"p_{k}"] = pfmt(p)
        N[f"ph_{k}"] = pfmt(a)
    N["holm_family"] = str(len(changed))
    N["df"] = str(n - 1)
    N["outside_n"] = str(sum(1 for k in changed if not rv.min() <= runs[k]["mse"] <= rv.max()))
    # Sigmoid and latent size
    a, b = runs["activation_sigmoid"]["mse"], runs["activation_none"]["mse"]
    N["sig_gap"] = dec(b - a, 4)
    N["sig_gap_x_range"] = dec((b - a) / (rv.max() - rv.min()), 1)
    N["sig_vs_none"] = pct(1 - a / b)
    N["lat2_over_16"] = dec(runs["latent_2"]["mse"] / runs["latent_16"]["mse"], 2)
    N["lat8_over_16"] = dec(runs["latent_8"]["mse"] / runs["latent_16"]["mse"], 2)
    N["lat2_over_mean"] = dec(runs["latent_2"]["mse"] / rmean, 2)
    N["lat8_over_mean"] = dec(runs["latent_8"]["mse"] / rmean, 2)
    for z in (2, 8, 16):
        N[f"compress_{z}"] = f"{784 // z}"
    # Schedules: rate used on each batch, in units of the constant rate
    i = np.arange(BATCHES)
    sched = {"step": 0.5 ** (i // STEP_EVERY), "exp": EXP_GAMMA ** i,
             "cos": 0.5 * (1 + np.cos(np.pi * i / BATCHES)),
             "lin": 1 - (1 - LINEAR_END) * i / BATCHES, "const": np.ones(BATCHES)}
    for k, s in sched.items():
        N[f"sum_{k}"] = dec(s.sum(), 1)
        N[f"share_{k}"] = pct(s.sum() / BATCHES, 0 if k == "const" else 1)
    cum = np.cumsum(sched["exp"])
    N["exp_90_batch"] = str(int(np.searchsorted(cum, 0.9 * cum[-1]) + 1))
    N["exp_sum_batches"] = dec(sched["exp"].sum(), 0)
    N["batches"] = thousands(BATCHES)
    N["gamma"] = dec(EXP_GAMMA, 2)
    N["step_every"] = str(STEP_EVERY)
    N["lin_end"] = dec(LINEAR_END, 1)
    # Evaluation interval
    pts = [runs[f"eval_interval_{k}"]["config"]["n_eval_points"] for k in (50, 100, 200)]
    tms = [runs[f"eval_interval_{k}"]["time"] for k in (50, 100, 200)]
    slope, icpt = np.polyfit(pts, tms, 1)
    N["pass_s"] = dec(slope, 1)
    N["pass_s2"] = dec(slope, 2)
    N["base_s"] = dec(icpt, 1)
    N["resid_max"] = dec(max(abs(np.polyval([slope, icpt], pts) - tms)), 1)
    N["eval50_over_200"] = pct(tms[0] / tms[2] - 1)
    N["eval100_over_200"] = pct(tms[1] / tms[2] - 1)
    N["passes_50"], N["passes_100"], N["passes_200"] = (str(p) for p in pts)
    others = [v["time"] for k, v in runs.items() if not k.startswith("eval_interval_50") and k != "eval_interval_200"]
    N["others_n"] = str(len(others))
    N["others_lo"], N["others_hi"] = dec(min(others), 1), dec(max(others), 1)
    N["others_mean"] = dec(float(np.mean(others)), 1)
    N["nine_pass_s"] = dec(9 * slope, 1)
    N["run_s"] = dec(float(np.mean(others)), 0)
    N["wide_slower"] = pct(runs["depth_deep"]["time"] / runs["depth_standard"]["time"] - 1)
    N["shallow_faster"] = pct(1 - runs["depth_shallow"]["time"] / runs["depth_standard"]["time"])
    N["wide_time"] = dec(runs["depth_deep"]["time"], 0)
    N["std_time"] = dec(runs["depth_standard"]["time"], 0)
    N["p_shallow"] = dec(runs["depth_shallow"]["params"] / 1e6, 1)
    N["p_std"] = dec(std_params / 1e6, 1)
    N["p_wide"] = dec(runs["depth_deep"]["params"] / 1e6, 1)
    N["p_course"] = "17.2"          # the course model's parameter count (17,215,635), printed by the model summary
    gaps = {k: v["train"] - v["mse"] for k, v in runs.items()}
    N["gap_lo"] = dec(min(g for k, g in gaps.items() if k != "depth_deep"), 4)
    N["gap_hi"] = dec(max(gaps.values()), 4)
    N["gap_deep"] = dec(abs(gaps["depth_deep"]), 4)
    N["gap_positive_n"] = str(sum(g > 0 for g in gaps.values()))
    N["wide_train"] = dec(runs["depth_deep"]["train"], 4)
    N["wide_test"] = dec(runs["depth_deep"]["mse"], 4)
    N["std_run_mse"] = dec(runs["depth_standard"]["mse"], 4)
    N["std_run_vs_shallow"] = pct(runs["depth_shallow"]["mse"] / runs["depth_standard"]["mse"] - 1)
    N["std_run_vs_wide"] = pct(runs["depth_deep"]["mse"] / runs["depth_standard"]["mse"] - 1)
    N["lr_none_mse"] = dec(runs["lr_none"]["mse"], 4)
    N["total_run_s"] = thousands(round(sum(v["time"] for v in runs.values())))
    N["n_runs3"] = str(len(runs))

    # ---- Second implementation (typed values; see the header)
    rep = np.array(list(SECOND_REPS.values()))
    smean, ssd = float(rep.mean()), float(rep.std(ddof=1))
    N["s_mean"] = dec(smean, 4)
    N["s_sd_pct"] = pct(ssd / smean)
    N["s_lo"], N["s_hi"] = dec(rep.min(), 4), dec(rep.max(), 4)
    ns = len(rep)
    sv = [v for _, v in SECOND_RUNS]
    st = [(v - smean) / (ssd * math.sqrt(1 + 1 / ns)) for v in sv]
    sp = np.array([2 * stats.t.sf(abs(t), ns - 1) for t in st])
    sadj = holm(sp)
    for key, v, t, p, a in zip(SECOND_KEYS, sv, st, sp, sadj):
        N[f"s_{key}_vs"] = pct(abs(v / smean - 1))
        N[f"s_{key}_signed"] = signed_pct(v / smean - 1)
        N[f"s_{key}_p"] = pfmt(p)
        N[f"s_{key}_ph"] = pfmt(a)
    N["s_family"] = str(len(sv))
    N["s_df"] = str(ns - 1)
    N["s_lat2_over_16"] = dec(sv[3] / sv[4], 2)
    N["s_epoch_12"] = pct(1 - SECOND_EPOCHS[1] / SECOND_EPOCHS[0])
    N["s_epoch_23"] = pct(1 - SECOND_EPOCHS[2] / SECOND_EPOCHS[1])
    N["s_holm_below_05"] = str(int(sum(adj < 0.05 for adj in sadj)))
    N["s_holm_max_clear"] = pfmt(max(sadj[i] for i in range(len(sadj)) if sadj[i] < 0.07 and sadj[i] >= 0.05))
    N["s_params"] = "1.38"
    return N, runs, e1, ep, rmean, (sv, st, sp, sadj)


def tables(N, runs, e1, ep):
    T = {}
    rows = ["\\begin{tabular}{rrrrr}", "\\toprule", "Batch & Updates & Time (s) & Train loss$^{\\mathrm{a}}$ & Test MSE \\\\", "\\midrule"]
    for bs in (64, 128, 256):
        rows.append(f"{bs} & {N[f'e1_upd_{bs}']} & {N[f'e1_time_{bs}']} & {N[f'e1_l100_{bs}']} & {N[f'e1_mse_{bs}']} \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    T["table_exp1.tex"] = "\n".join(rows) + "\n"
    rows = ["\\begin{tabular}{rrrrr}", "\\toprule", "Epoch & Train loss$^{\\mathrm{a}}$ & Test MSE & Epoch time (s) & Total (s) \\\\", "\\midrule"]
    for e in (1, 2, 3):
        rows.append(f"{e} & {N[f'e2_l100_{e}']} & {N[f'e2_mse_{e}']} & {N[f'e2_time_{e}']} & {N[f'e2_cum_{e}']} \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    T["table_exp2.tex"] = "\n".join(rows) + "\n"
    label = {"latent_2": "Latent size 2", "latent_8": "Latent size 8", "latent_16": "Latent size 16$^{\\dagger}$",
             "activation_none": "Linear output$^{\\dagger}$", "activation_sigmoid": "Sigmoid output",
             "lr_none": "Constant rate$^{\\dagger}$", "lr_step": "Step schedule", "lr_exponential": "Exponential schedule",
             "lr_cosine": "Cosine schedule", "lr_linear": "Linear schedule", "depth_shallow": "Shallow model",
             "depth_standard": "Standard model$^{\\dagger}$", "depth_deep": "Wide decoder",
             "eval_interval_50": "Evaluate every 50$^{\\dagger}$", "eval_interval_100": "Evaluate every 100$^{\\dagger}$",
             "eval_interval_200": "Evaluate every 200$^{\\dagger}$"}
    rows = ["\\begin{tabular}{lrrrrrr}", "\\toprule",
            "Run & Parameters (M) & Train loss$^{\\mathrm{a}}$ & Test MSE & Time (s) & vs.\\ mean & Holm $p$ \\\\", "\\midrule"]
    rmean = float(np.mean([runs[k]["mse"] for k in ["latent_16", "activation_none", "lr_none", "depth_standard", "eval_interval_50", "eval_interval_100", "eval_interval_200"]]))
    for k, v in runs.items():
        ph = N.get(f"ph_{k}", "")
        rows.append(f"{label[k]} & {dec(v['params'] / 1e6, 1)} & {dec(v['train'], 4)} & {dec(v['mse'], 4)} & {dec(v['time'], 0)} & "
                    f"{signed_pct(v['mse'] / rmean - 1)}\\% & {ph} \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    T["table_exp3.tex"] = "\n".join(rows) + "\n"
    return T


def second_table(N, sv):
    rows = ["\\begin{tabular}{lrrr}", "\\toprule", "Run & Test MSE & vs.\\ mean & Holm $p$ \\\\", "\\midrule"]
    for (lab, v), key in zip(SECOND_RUNS, SECOND_KEYS):
        rows.append(f"{lab} & {dec(v, 4)} & {N[f's_{key}_signed']}\\% & {N[f's_{key}_ph']} \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(rows) + "\n"


def main():
    N, runs, e1, ep, rmean, sec = compute()
    T = tables(N, runs, e1, ep)
    T["table_second.tex"] = second_table(N, sec[0])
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
