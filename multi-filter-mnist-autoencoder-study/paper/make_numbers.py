# make_numbers.py
# Writes the numbers and tables used by main.tex from the committed result files, so that the
# numbers in the paper are not typed by hand. Exceptions are listed in the paper's
# "Reproducing the results" section: the two models' parameter counts, the number of batches per
# epoch, the plain-language filter descriptions, and the offsets in Table I (TYPED, DESCRIPTION,
# and the batches_per_epoch line below).
#
# Inputs (relative to the project folder):
#   hw5_results/full_filter_comparison/filter_comparison_20260130_171202/
#       full_test/full_test_summary.csv, per_image_mse.csv   seven filters on all 10,000 test images
#       logs/training_log_<filter>_*.csv                      epoch-mean training loss and time
#   hw5_results/individual_filter_results/exp_*/             four one-epoch runs of the course model
#
# Outputs (in paper/): numbers.tex and table_filters.tex, table_targets.tex, table_results.tex,
#   table_norm.tex
#
# Usage (from the project folder or from paper/):
#     python paper/make_numbers.py

import csv
import math
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
from scipy import stats

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
RUN = ROOT / "hw5_results/full_filter_comparison/filter_comparison_20260130_171202"
SINGLE = ROOT / "hw5_results/individual_filter_results"
SINGLE_RUN = SINGLE / "exp_20260130_145231"

FILTERS = ["BLUR", "SMOOTH", "EMBOSS", "SHARPEN", "EDGE_ENHANCE", "FIND_EDGES", "CONTOUR"]
LABEL = {"BLUR": "BLUR", "SMOOTH": "SMOOTH", "EMBOSS": "EMBOSS", "SHARPEN": "SHARPEN",
         "EDGE_ENHANCE": "EDGE\\_ENHANCE", "FIND_EDGES": "FIND\\_EDGES", "CONTOUR": "CONTOUR"}

# Typed from the study notes (the printed model summaries and Pillow's kernels).
TYPED = {
    "params_comparison": "2,135,569",
    "params_course": "17,215,633",
    "params_comparison_m": "2.1",
    "params_course_m": "17.2",
}
DESCRIPTION = {  # plain description of each Pillow kernel; offset added after the kernel is applied
    "BLUR": ("Average of the 16 pixels on a ring around the center", "0"),
    "SMOOTH": ("Weighted 3$\\times$3 average", "0"),
    "EMBOSS": ("Diagonal first difference", "128"),
    "SHARPEN": ("Twice the center minus the neighbor mean", "0"),
    "EDGE_ENHANCE": ("Center plus half the Laplacian", "0"),
    "FIND_EDGES": ("Laplacian, negatives clipped to 0", "0"),
    "CONTOUR": ("Laplacian on a white background", "255"),
}


def dec(x, places):
    q = Decimal(1).scaleb(-places)
    return str(Decimal(repr(round(float(x), 9))).quantize(q, rounding=ROUND_HALF_UP))


def pct(x, places=1):
    return dec(100 * x, places)


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def ranks(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    r = [0] * len(vals)
    for pos, i in enumerate(order, 1):
        r[i] = pos
    return r


def compute():
    N = dict(TYPED)
    S = {r["filter"]: r for r in read(RUN / "full_test/full_test_summary.csv")}
    f = lambda k, c: float(S[k][c])
    for k in FILTERS:
        K = k.lower()
        N[f"{K}_mse"] = dec(f(k, "model_mse"), 4)
        N[f"{K}_mae"] = dec(f(k, "model_mae"), 4)
        N[f"{K}_id"] = dec(f(k, "identity_mse"), 4)
        N[f"{K}_aff"] = dec(f(k, "affine_input_mse"), 4)
        N[f"{K}_mean"] = dec(f(k, "mean_image_mse"), 4)
        N[f"{K}_aff_a"] = dec(f(k, "affine_a"), 3)
        N[f"{K}_aff_b"] = dec(f(k, "affine_b"), 3)
        N[f"{K}_r_id"] = dec(f(k, "model_over_identity"), 2)
        N[f"{K}_r_aff"] = dec(f(k, "model_over_affine_input"), 2)
        N[f"{K}_r_mean"] = dec(f(k, "model_over_mean_image"), 3)
        N[f"{K}_r_gv"] = dec(f(k, "model_over_global_var"), 3)
        N[f"{K}_gv"] = dec(f(k, "target_global_var"), 4)
        N[f"{K}_pv"] = dec(f(k, "target_pixel_var"), 4)
        N[f"{K}_tmean"] = dec(f(k, "target_mean"), 3)
        N[f"{K}_shared"] = pct((f(k, "target_global_var") - f(k, "target_pixel_var")) / f(k, "target_global_var"))
        N[f"{K}_zero"] = pct(f(k, "share_zero"), 1)
        N[f"{K}_one"] = pct(f(k, "share_one"), 1)
        N[f"{K}_imin"] = dec(f(k, "per_image_min"), 4)
        N[f"{K}_imed"] = dec(f(k, "per_image_median"), 4)
        N[f"{K}_imax"] = dec(f(k, "per_image_max"), 4)
        N[f"{K}_se"] = dec(f(k, "se_of_100_image_mean"), 4)
        N[f"{K}_se_pct"] = pct(f(k, "se_of_100_image_mean") / f(k, "model_mse"))
    m = [f(k, "model_mse") for k in FILTERS]
    rm = ranks(m)
    rmean = ranks([f(k, "model_over_mean_image") for k in FILTERS])
    rgv = ranks([f(k, "model_over_global_var") for k in FILTERS])
    for k, a, b, c in zip(FILTERS, rm, rmean, rgv):
        N[f"{k.lower()}_rk_mse"], N[f"{k.lower()}_rk_mean"], N[f"{k.lower()}_rk_gv"] = str(a), str(b), str(c)
    srt = sorted(m)
    ratios = [srt[i + 1] / srt[i] for i in range(len(srt) - 1)]
    N["nb_lo"] = pct(min(ratios) - 1, 0)
    N["nb_hi"] = pct(max(ratios) - 1, 0)
    # models that lose to the identity or to the affine copy
    N["n_lose_id"] = str(sum(f(k, "model_over_identity") > 1 and k not in ("EMBOSS", "CONTOUR") for k in FILTERS))
    N["n_lose_aff"] = str(sum(f(k, "model_over_affine_input") > 1 for k in FILTERS))
    N["n_beat_mean"] = str(sum(f(k, "model_over_mean_image") < 1 for k in FILTERS))
    N["smooth_over_aff_pct"] = pct(f("SMOOTH", "model_over_affine_input") - 1)
    N["emb_vs_con_mean"] = pct(f("EMBOSS", "model_over_mean_image") / f("CONTOUR", "model_over_mean_image") - 1)
    lo3 = [f(k, "model_over_mean_image") for k in ("FIND_EDGES", "CONTOUR", "EMBOSS")]
    N["last3_lo"], N["last3_hi"] = dec(min(lo3), 2), dec(max(lo3), 2)
    N["other4_hi"] = dec(max(f(k, "model_over_mean_image") for k in ("BLUR", "SMOOTH", "SHARPEN", "EDGE_ENHANCE")), 2)
    N["border_px"] = str(4 * 28 - 4)
    N["fe_sd_over_mean"] = dec(f("FIND_EDGES", "per_image_sd") / f("FIND_EDGES", "model_mse"), 2)
    N["sampling_max_pct"] = pct(max(f(k, "per_image_sd") / 100 / f(k, "model_mse") for k in FILTERS), 1)
    N["sampling_min_pct"] = pct(min(f(k, "per_image_sd") / 100 / f(k, "model_mse") for k in FILTERS), 1)

    # per-digit means from the per-image file
    rows = read(RUN / "full_test/per_image_mse.csv")
    lab = np.array([int(r["label"]) for r in rows])
    per = {k: np.array([float(r[k]) for r in rows]) for k in FILTERS}
    N["n_rows"] = f"{len(rows):,}"
    N["n_test"] = N["n_rows"]          # test images scored, one row each in per_image_mse.csv
    digit_means = {k: [per[k][lab == d].mean() for d in range(10)] for k in ("BLUR", "FIND_EDGES", "CONTOUR")}
    for k, v in digit_means.items():
        N[f"dig_{k.lower()}_lo"] = dec(min(v), 4)
        N[f"dig_{k.lower()}_hi"] = dec(max(v), 4)
        N[f"dig_{k.lower()}_lo_digit"] = str(int(np.argmin(v)))
        N[f"dig_{k.lower()}_hi_digit"] = str(int(np.argmax(v)))

    # training logs
    tr = {}
    for k in FILTERS:
        rows = read(next((RUN / "logs").glob(f"training_log_{k.lower()}_*.csv")))
        tr[k] = ([float(r["Loss"]) for r in rows], sum(float(r["Time_s"]) for r in rows))
        for e in range(5):
            N[f"{k.lower()}_tr{e + 1}"] = dec(tr[k][0][e], 4)
        N[f"{k.lower()}_trfall"] = pct(1 - tr[k][0][4] / tr[k][0][3])
        N[f"{k.lower()}_trtime"] = dec(tr[k][1], 1)
    falls = [1 - tr[k][0][4] / tr[k][0][3] for k in FILTERS]
    N["trfall_lo"], N["trfall_hi"] = pct(min(falls)), pct(max(falls))
    tot = sum(v[1] for v in tr.values())
    N["train_total_s"] = dec(tot, 1)
    N["train_per_filter_s"] = dec(tot / 7, 1)
    N["train_per_epoch_s"] = dec(tot / 35, 1)
    n_ep = {len(v[0]) for v in tr.values()}
    assert len(n_ep) == 1
    N["epochs"] = str(n_ep.pop())      # rows per training log
    N["batches_per_epoch"] = "938"     # ceil(60,000 / 64), from the code

    # single-filter run, and four runs of the same setting
    one = {r["filter"]: r for r in read(SINGLE_RUN / "full_test/full_test_summary.csv")}["FIND_EDGES"]
    ep = read(next((SINGLE_RUN / "logs").glob("epoch_summary_*.csv")))[0]
    log = read(next((SINGLE_RUN / "logs").glob("training_log_*.csv")))
    N["one_time"] = dec(float(ep["time"]), 2)
    N["one_mse"] = dec(float(one["model_mse"]), 4)
    N["one_mae"] = dec(float(one["model_mae"]), 4)
    N["one_epoch_mean"] = dec(float(ep["loss"]), 4)
    N["one_first_batch"] = dec(float(log[0]["batch_loss"]), 4)
    N["one_last100"] = dec(float(np.mean([float(r["batch_loss"]) for r in log[-100:]])), 4)
    N["one_batches"] = str(len(log))
    N["one_over_id"] = dec(float(one["model_mse"]) / f("FIND_EDGES", "identity_mse"), 2)
    N["one_over_mean"] = dec(float(one["model_mse"]) / f("FIND_EDGES", "mean_image_mse"), 3)
    N["one_vs_comp"] = pct(float(one["model_mse"]) / f("FIND_EDGES", "model_mse") - 1)
    runs = []
    for d in sorted(SINGLE.glob("exp_*")):
        runs.append(float(read(d / "full_test/full_test_summary.csv")[0]["model_mse"]))
    a = np.array(runs)
    N["rep_n"] = str(len(a))
    N["rep_lo"], N["rep_hi"] = dec(a.min(), 4), dec(a.max(), 4)
    N["rep_mean"] = dec(a.mean(), 4)
    sd = float(a.std(ddof=1))
    N["rep_sd_pct"] = pct(sd / a.mean())
    N["rep_range_pct"] = pct((a.max() - a.min()) / a.mean())
    lo = sd * math.sqrt((len(a) - 1) / stats.chi2.ppf(0.975, len(a) - 1))
    hi = sd * math.sqrt((len(a) - 1) / stats.chi2.ppf(0.025, len(a) - 1))
    N["rep_sd_lo_pct"], N["rep_sd_hi_pct"] = pct(lo / a.mean()), pct(hi / a.mean())
    return N, S, per, tr


def tables(N, S):
    T = {}
    rows = ["\\begin{tabular}{lp{4.0cm}r}", "\\toprule", "Filter & Operation & Offset \\\\", "\\midrule"]
    for k in FILTERS:
        d, o = DESCRIPTION[k]
        rows.append(f"{LABEL[k]} & {d} & {o} \\\\")
    T["table_filters.tex"] = "\n".join(rows + ["\\bottomrule", "\\end{tabular}"]) + "\n"
    rows = ["\\begin{tabular}{lrrrr}", "\\toprule", "Target & Mean & Global var. & Per-pixel var. & Shared (\\%) \\\\", "\\midrule"]
    for k in FILTERS:
        K = k.lower()
        rows.append(f"{LABEL[k]} & {N[K + '_tmean']} & {N[K + '_gv']} & {N[K + '_pv']} & {N[K + '_shared']} \\\\")
    T["table_targets.tex"] = "\n".join(rows + ["\\bottomrule", "\\end{tabular}"]) + "\n"
    rows = ["\\begin{tabular}{lrrrrr}", "\\toprule",
            "Filter & Model MSE & Model MAE & Identity$^{\\mathrm{a}}$ & Affine input & Mean image \\\\", "\\midrule"]
    for k in FILTERS:
        K = k.lower()
        m = float(S[k]["model_mse"])
        cells = []
        for c, col in (("id", "identity_mse"), ("aff", "affine_input_mse"), ("mean", "mean_image_mse")):
            v = N[f"{K}_{c}"]
            beats = float(S[k][col]) < m and not (c == "id" and k in ("EMBOSS", "CONTOUR"))
            cells.append(f"\\textbf{{{v}}}" if beats else v)
        rows.append(f"{LABEL[k]} & {N[K + '_mse']} & {N[K + '_mae']} & {cells[0]} & {cells[1]} & {cells[2]} \\\\")
    T["table_results.tex"] = "\n".join(rows + ["\\bottomrule", "\\end{tabular}"]) + "\n"
    rows = ["\\begin{tabular}{lrrrrr}", "\\toprule",
            " & Raw MSE & \\multicolumn{2}{c}{Model / mean image} & \\multicolumn{2}{c}{Model / global var.} \\\\",
            "\\cmidrule(lr){2-2}\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
            "Filter & Rank & Ratio & Rank & Ratio & Rank \\\\", "\\midrule"]
    for k in FILTERS:
        K = k.lower()
        rows.append(f"{LABEL[k]} & {N[K + '_rk_mse']} & {N[K + '_r_mean']} & {N[K + '_rk_mean']} & {N[K + '_r_gv']} & {N[K + '_rk_gv']} \\\\")
    T["table_norm.tex"] = "\n".join(rows + ["\\bottomrule", "\\end{tabular}"]) + "\n"
    return T


def main():
    N, S, per, tr = compute()
    T = tables(N, S)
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
