# make_numbers.py
# Writes the numbers and tables used by main.tex from the committed result files, so that the
# numbers in the paper are not typed by hand. The exceptions are listed in the paper's
# "Reproducing the results" section: the values in TYPED below.
#
# Inputs (relative to the project folder):
#   hw7_output/colab_results/hw7_results_20260208_185411/all_results.json        losses, image statistics, timing
#   hw7_output/colab_results/hw7_results_20260208_185411/sample_statistics.csv   per-image statistics of the 120 samples
#   hw7_output/eval_noise/seed1.npz to seed6.npz                                  the loss recomputed on the frozen checkpoint
#
# Outputs (in paper/): numbers.tex, table_loss.tex, table_noise.tex, table_models.tex, table_color.tex
#
# Usage (from the project folder or from paper/):
#     python paper/make_numbers.py

import csv
import json
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
from scipy import stats

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
RUN = ROOT / "hw7_output/colab_results/hw7_results_20260208_185411"
NOISE = ROOT / "hw7_output/eval_noise"

sys.path.insert(0, str(ROOT / "hw7_scripts"))
from sample_statistics import between_share, sampler_test  # noqa: E402  (the definitions the summaries use)

# Typed. These come from the model definition or the checkpoint file, not from a result file.
TYPED = {
    "n_params": "63,151,235",   # parameters of the UNet2DModel as configured in the notebook (cell 11)
    "ckpt_mb": "253",           # size of GA7Fepoch50.pt in MB (252,744,083 bytes), not in the repository
}

SAMPLERS = ["ga7e", "ga7g", "ga7h"]
SNAME = {"ga7e": "GA7E", "ga7g": "GA7G", "ga7h": "GA7H"}
STATS = [("mean_brightness", "br", "Brightness"), ("std_brightness", "brsd", "Brightness SD"),
         ("dynamic_range", "dr", "Dynamic range"), ("edge_density", "ed", "Edge density")]
PER_IMAGE = [("blue_minus_red", "bmr", "Blue $-$ red")] + STATS


def dec(x, places):
    q = Decimal(1).scaleb(-places)
    return str(Decimal(repr(round(float(x), 10))).quantize(q, rounding=ROUND_HALF_UP))


def sgn(x, places):
    """Signed, with the minus written for LaTeX text ($-$) and an explicit plus."""
    s = dec(x, places)
    if s.startswith("-"):
        return "$-$" + s[1:]
    return "+" + s


def neg(x, places):
    s = dec(x, places)
    return "$-$" + s[1:] if s.startswith("-") else s


def pval(p, places=3):
    return dec(p, places)


def sci_tex(p):
    m, e = f"{p:.1e}".split("e")
    return f"\\ensuremath{{{m}\\times10^{{{int(e)}}}}}"


def sci_md(p):
    m, e = f"{p:.1e}".split("e")
    sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"{m} × 10{str(int(e)).translate(sup)}"


def compute():
    N = dict(TYPED)
    d = json.load(open(RUN / "all_results.json"))
    meta = d["metadata"]
    runs = {int(k): v for k, v in d["results"].items()}
    K = sorted(runs)
    loss = {k: np.array(runs[k]["epoch_losses"]) for k in K}

    # setup recorded in the file
    cfg = meta["config"]
    N["n_runs"] = str(len(K))
    N["n_epochs_all"] = str(sum(len(loss[k]) for k in K))
    N["base_epoch"] = str(cfg["base_epoch"])
    N["last_total"] = str(cfg["base_epoch"] + max(K))

    # all 55 epochs
    allv = np.concatenate([loss[k] for k in K])
    N["all_min"] = dec(allv.min(), 6)
    N["all_max"] = dec(allv.max(), 6)
    N["all_mean"] = dec(allv.mean(), 6)
    N["all_mean5"] = dec(allv.mean(), 5)
    N["all_sd"] = dec(allv.std(ddof=1), 6)
    N["all_span"] = dec(allv.max() - allv.min(), 5)
    kmin = [(k, i) for k in K for i, v in enumerate(loss[k]) if v == allv.min()][0]
    N["all_min_run"] = str(kmin[0])
    N["all_min_epoch"] = str(cfg["base_epoch"] + kmin[1] + 1)

    # first epochs and later epochs
    first = np.array([loss[k][0] for k in K])
    later = np.concatenate([loss[k][1:] for k in K])
    N["first_mean"] = dec(first.mean(), 6)
    N["first_mean4"] = dec(first.mean(), 4)
    N["first_sd"] = dec(first.std(ddof=1), 6)
    N["first_sd4"] = dec(first.std(ddof=1), 4)
    N["first_rel"] = dec(first.std(ddof=1) / first.mean() * 100, 1)
    lo, hi = [first.std(ddof=1) * np.sqrt(9 / stats.chi2.ppf(q, 9)) / first.mean() * 100 for q in (0.975, 0.025)]
    N["first_rel_lo"], N["first_rel_hi"] = dec(lo, 1), dec(hi, 1)
    N["first_lo"], N["first_hi"] = dec(first.min(), 4), dec(first.max(), 4)
    N["first_lo6"], N["first_hi6"] = dec(first.min(), 6), dec(first.max(), 6)
    N["first_span_pct"] = dec((first.max() - first.min()) / (allv.max() - allv.min()) * 100, 0)
    N["n_later"] = str(len(later))
    N["later_mean"] = dec(later.mean(), 6)
    N["later_mean4"] = dec(later.mean(), 4)
    N["later_sd"] = dec(later.std(ddof=1), 6)
    N["later_sd5"] = dec(later.std(ddof=1), 5)
    N["later_rel"] = dec(later.std(ddof=1) / later.mean() * 100, 1)
    N["later_lo"], N["later_hi"] = dec(later.min(), 4), dec(later.max(), 4)
    N["later_lo5"], N["later_hi5"] = dec(later.min(), 5), dec(later.max(), 5)
    N["span_in_sd"] = dec((allv.max() - allv.min()) / later.std(ddof=1), 1)

    # first epoch against the rest of its run (runs with two or more epochs)
    multi = [k for k in K if len(loss[k]) >= 2]
    diff = np.array([loss[k][0] - loss[k][1:].mean() for k in multi])
    rel = np.array([(loss[k][0] - loss[k][1:].mean()) / loss[k][1:].mean() * 100 for k in multi])
    N["n_multi"] = str(len(multi))
    N["n_first_higher"] = str(int((diff > 0).sum()))
    N["diff_mean"] = dec(diff.mean(), 4)
    N["diff_mean6"] = dec(diff.mean(), 6)
    ci = stats.t.interval(0.95, len(diff) - 1, loc=diff.mean(), scale=stats.sem(diff))
    N["diff_lo"], N["diff_hi"] = dec(ci[0], 4), dec(ci[1], 4)
    N["diff_rel"] = dec(rel.mean(), 1)
    N["diff_rel_med"] = dec(np.median(rel), 1)
    N["sign_p"] = pval(stats.binomtest(int((diff > 0).sum()), len(diff), 0.5).pvalue)
    tt = stats.ttest_1samp(diff, 0.0)
    N["diff_t"] = dec(tt.statistic, 2)
    N["diff_t_p"] = pval(tt.pvalue)
    N["wilcoxon_p"] = pval(stats.wilcoxon(diff).pvalue)
    neg_runs = [k for k, x in zip(multi, diff) if x < 0]
    N["neg_run"] = str(neg_runs[0])
    N["neg_diff"] = neg(diff[multi.index(neg_runs[0])], 4)
    N["pooled_first"], N["pooled_later"] = dec(first.mean(), 4), dec(later.mean(), 4)

    # trend after the first epoch: one slope per run
    slope_runs = [k for k in K if len(loss[k]) >= 3]
    slopes = np.array([stats.linregress(np.arange(len(loss[k]) - 1), loss[k][1:]).slope for k in slope_runs])
    N["n_slope_runs"] = str(len(slopes))
    N["n_slopes_up"] = str(int((slopes > 0).sum()))
    N["slope_mean"] = neg(slopes.mean(), 6)
    sci = stats.t.interval(0.95, len(slopes) - 1, loc=slopes.mean(), scale=stats.sem(slopes))
    N["slope_lo"], N["slope_hi"] = neg(sci[0], 6), "+" + dec(sci[1], 6)
    N["slope_lo4"], N["slope_hi4"] = neg(sci[0], 4), "+" + dec(sci[1], 4)
    N["slope_p"] = dec(stats.ttest_1samp(slopes, 0.0).pvalue, 2)
    N["slope_sign_p"] = dec(stats.binomtest(int((slopes > 0).sum()), len(slopes), 0.5).pvalue, 1)
    nsteps = max(K) - 2  # epochs 52 to 60
    N["slope_steps"] = str(nsteps)
    N["slope_lo_span"], N["slope_hi_span"] = neg(sci[0] * nsteps, 4), "+" + dec(sci[1] * nsteps, 4)
    N["slope_lo_pct"] = neg(sci[0] * nsteps / later.mean() * 100, 1)
    N["slope_hi_pct"] = "+" + dec(sci[1] * nsteps / later.mean() * 100, 1)
    ep, lv = [], []
    for k in K:
        for i, v in enumerate(loss[k][1:]):
            ep.append(cfg["base_epoch"] + i + 2)
            lv.append(v)
    lr = stats.linregress(ep, lv)
    q = stats.t.ppf(0.975, len(lv) - 2)
    N["pooled_slope"] = "+" + dec(lr.slope, 7)
    N["pooled_p"] = dec(lr.pvalue, 2)
    N["pooled_lo_pct"] = neg((lr.slope - q * lr.stderr) * nsteps / later.mean() * 100, 1)
    N["pooled_hi_pct"] = "+" + dec((lr.slope + q * lr.stderr) * nsteps / later.mean() * 100, 1)
    last = np.array([loss[k][-1] for k in K])
    sp = stats.spearmanr(K, last)
    N["last_rho"] = neg(sp.correlation, 2)
    N["last_rho_p"] = dec(sp.pvalue, 2)
    N["n_rise"] = str(sum(bool(np.any(np.diff(loss[k]) > 0)) for k in multi))
    N["n_rise_later"] = str(sum(bool(np.any(np.diff(loss[k][1:]) > 0)) for k in K if len(loss[k]) >= 3))
    K2 = [k for k in K if len(loss[k]) >= 2]
    sp2 = stats.spearmanr(K2, [loss[k][-1] for k in K2])
    N["last_rho_2"], N["last_rho_2_p"] = neg(sp2.correlation, 2), dec(sp2.pvalue, 2)
    N["run10_last"] = dec(loss[max(K)][-1], 4)
    N["run10_lo"], N["run10_hi"] = dec(loss[max(K)].min(), 4), dec(loss[max(K)].max(), 4)
    N["run10_lo5"], N["run10_hi5"] = dec(loss[max(K)].min(), 5), dec(loss[max(K)].max(), 5)
    # bounds for "values between": rounded outward, so the range contains every raw value
    N["run10_floor5"] = f"{np.floor(loss[max(K)].min() * 1e5) / 1e5:.5f}"
    N["run10_ceil5"] = f"{np.ceil(loss[max(K)].max() * 1e5) / 1e5:.5f}"

    # evaluation noise on the frozen checkpoint (stand-in images)
    files = sorted(NOISE.glob("seed*.npz"), key=lambda f: int(f.stem[4:]))
    zs = [np.load(f) for f in files]
    reps = np.array([z["batch"].mean() for z in zs])
    L = np.concatenate([z["loss"] for z in zs])
    T = np.concatenate([z["t"] for z in zs])
    N["n_seeds"] = str(len(reps))
    for i, r in enumerate(reps, 1):
        N[f"seed{i}"] = dec(r, 6)
    N["seed_mean"] = dec(reps.mean(), 5)
    N["seed_sd"] = dec(reps.std(ddof=1), 5)
    N["seed_rel"] = dec(reps.std(ddof=1) / reps.mean() * 100, 1)
    n = len(reps)
    lo, hi = [reps.std(ddof=1) * np.sqrt((n - 1) / stats.chi2.ppf(q_, n - 1)) / reps.mean() * 100 for q_ in (0.975, 0.025)]
    N["seed_rel_lo"], N["seed_rel_hi"] = dec(lo, 1), dec(hi, 1)
    N["seed_lo"], N["seed_hi"] = dec(reps.min(), 4), dec(reps.max(), 4)
    N["n_draws"] = f"{len(L):,}"
    sd1 = L.std(ddof=1)
    N["img_sd"] = dec(sd1, 5)
    N["img_mean"] = dec(L.mean(), 5)
    N["formula_sd"] = dec(sd1 / np.sqrt(1000), 5)
    N["formula_rel"] = dec(sd1 / np.sqrt(1000) / L.mean() * 100, 1)
    lo_t, hi_t = L[T < 10].mean(), L[T >= 700].mean()
    N["t_low_loss"], N["t_high_loss"] = dec(lo_t, 4), dec(hi_t, 4)
    N["t_ratio"] = dec(lo_t / hi_t, 0)
    bins = T // 10
    present = np.unique(bins)
    var_within = np.mean([L[bins == k].var(ddof=1) for k in present if (bins == k).sum() > 1])
    var_between = np.var([L[bins == k].mean() for k in present])
    # share of the per-image variance between bins, each bin weighted by its draws (a one-way decomposition)
    ss_between = sum((bins == k).sum() * (L[bins == k].mean() - L.mean()) ** 2 for k in present)
    N["between_bins_pct"] = dec(ss_between / ((L - L.mean()) ** 2).sum() * 100, 0)
    N["even_sd"] = dec(np.sqrt(var_within / 1000), 5)
    N["noise_lo_abs"] = dec(float(N["formula_rel"]) / 100 * allv.mean(), 4)
    N["noise_hi_abs"] = dec(float(N["seed_rel"]) / 100 * allv.mean(), 4)
    # the estimate's two ends, quoted as "about 6%"
    N["noise_lo_rel"], N["noise_hi_rel"] = N["formula_rel"], N["seed_rel"]

    # image statistics as recorded (four images per sampler and model)
    ep_tot = [runs[k]["total_epochs"] for k in K]
    rhos, ps = [], []
    for s in SAMPLERS:
        for key, short, _ in STATS:
            v = [runs[k][f"{s}_stats"][f"avg_{key}"] for k in K]
            r = stats.spearmanr(ep_tot, v)
            rhos.append(r.correlation)
            ps.append(r.pvalue)
            N[f"{s}_{short}_mean"] = dec(np.mean(v), 4)
            N[f"{s}_{short}_sdm"] = dec(np.std(v, ddof=1), 4)
            N[f"{s}_{short}_first"] = dec(v[0], 4)
            N[f"{s}_{short}_last"] = dec(v[-1], 4)
            N[f"{s}_{short}_rho"] = sgn(r.correlation, 2)
            N[f"{s}_{short}_rho_p"] = dec(r.pvalue, 2)
            N[f"{s}_{short}_change"] = sgn((v[-1] - v[0]) / v[0] * 100, 2)
            w = [runs[k][f"{s}_stats"][f"std_{key}"] for k in K]
            N[f"{s}_{short}_within"] = dec(np.mean(w), 4)
            N[f"{s}_{short}_within_first"] = dec(w[0], 4)
            N[f"{s}_{short}_within_last"] = dec(w[-1], 4)
    N["n_series"] = str(len(rhos))
    N["rho_min"], N["rho_max"] = neg(min(rhos), 2), "+" + dec(max(rhos), 2)
    N["rho_p_min"], N["rho_p_max"] = dec(min(ps), 2), dec(max(ps), 2)
    N["n_series_sig"] = str(sum(p < 0.05 for p in ps))
    tcrit = stats.t.ppf(0.975, len(K) - 2)
    N["rho_crit"] = dec(tcrit / np.sqrt(len(K) - 2 + tcrit ** 2), 2)
    dr = {k: runs[k]["ga7e_stats"]["avg_dynamic_range"] for k in K}
    N["ga7e_dr_56"] = dec(dr[6], 4)
    # what the ten four-image means would vary by if the models did not differ (sample variance within a model)
    for key, short in (("dynamic_range", "dr"), ("mean_brightness", "br")):
        wv = [runs[k]["ga7e_stats"][f"std_{key}"] ** 2 * 4 / 3 for k in K]
        N[f"ga7e_{short}_noise_sd"] = dec(np.sqrt(np.mean(wv) / 4), 4)
    N["dr_avg_first"] = dec(np.mean([runs[1][f"{s}_stats"]["avg_dynamic_range"] for s in SAMPLERS]), 4)
    N["dr_avg_last"] = dec(np.mean([runs[10][f"{s}_stats"]["avg_dynamic_range"] for s in SAMPLERS]), 4)

    # Friedman test, samplers with the models as blocks
    fried = {}
    for key, short, _ in STATS:
        m = np.array([[runs[k][f"{s}_stats"][f"avg_{key}"] for s in SAMPLERS] for k in K])
        fr = stats.friedmanchisquare(*m.T)
        fried[short] = fr.pvalue
        N[f"fried_{short}_p"] = dec(fr.pvalue, 3)
    N["fried_p_min"], N["fried_p_max"] = dec(min(fried.values()), 3), dec(max(fried.values()), 3)

    # per-image statistics (12 images per model)
    rows = list(csv.DictReader(open(RUN / "sample_statistics.csv")))
    epoch = np.array([int(r["epoch"]) for r in rows])
    sampler = np.array([r["sampler"] for r in rows])
    E = sorted(set(epoch))
    N["n_images"] = str(len(rows))
    N["n_per_model"] = str(len(rows) // len(E))
    mtab = []
    sp_ps = []
    for key, short, label in PER_IMAGE:
        v = np.array([float(r[key]) for r in rows])
        groups = [v[epoch == e] for e in E]
        F, p = stats.f_oneway(*groups)
        share = between_share(groups)
        sr = stats.spearmanr(E, [g.mean() for g in groups])
        sF, sp_ = sampler_test(v, epoch, sampler)
        N[f"m_{short}_F"] = dec(F, 2)
        N[f"m_{short}_p"] = sci_tex(p) if p < 0.001 else dec(p, 3)
        N[f"m_{short}_p_md"] = sci_md(p) if p < 0.001 else dec(p, 3)
        N[f"m_{short}_share"] = dec(share, 2)
        N[f"m_{short}_share_pct"] = dec(share * 100, 0)
        N[f"m_{short}_rho"] = sgn(sr.correlation, 2)
        N[f"m_{short}_rho_p"] = dec(sr.pvalue, 2)
        N[f"m_{short}_sF"] = dec(sF, 2)
        N[f"m_{short}_sp"] = dec(sp_, 2)
        sp_ps.append(sp_)
        N[f"m_{short}_kw_p"] = dec(stats.kruskal(*groups).pvalue, 3)
        mtab.append((label, N[f"m_{short}_F"], N[f"m_{short}_p"], N[f"m_{short}_share"],
                     N[f"m_{short}_rho"], N[f"m_{short}_rho_p"], N[f"m_{short}_sF"], N[f"m_{short}_sp"]))
    N["m_sp_min"], N["m_sp_max"] = dec(min(sp_ps), 2), dec(max(sp_ps), 2)
    # color by model
    ctab = []
    for e in E:
        sel = epoch == e
        r_ = np.array([float(r["mean_r"]) for r in rows])[sel]
        b_ = np.array([float(r["mean_b"]) for r in rows])[sel]
        br = np.array([float(r["mean_brightness"]) for r in rows])[sel]
        bmr = np.array([float(r["blue_minus_red"]) for r in rows])[sel]
        nb = int((bmr > 0).sum())
        N[f"c{e}_br"] = dec(br.mean(), 3)
        N[f"c{e}_bmr"] = sgn(bmr.mean(), 3)
        N[f"c{e}_nb"] = str(nb)
        ctab.append((str(e), dec(r_.mean(), 3), dec(b_.mean(), 3), N[f"c{e}_br"], N[f"c{e}_bmr"], f"{nb} of {sel.sum()}"))
    N["br_hi_epoch"] = str(E[int(np.argmax([float(N[f'c{e}_br']) for e in E]))])
    N["nb_lo_epoch"] = str(E[int(np.argmin([int(N[f'c{e}_nb']) for e in E]))])
    N["nb_hi_epoch"] = str(E[int(np.argmax([int(N[f'c{e}_nb']) for e in E]))])

    # timing
    tm = d["timing"]
    tr = [t["train_time_sec"] for t in tm]
    fit = stats.linregress([t["additional_epochs"] for t in tm], tr)
    N["t_per_epoch"] = dec(fit.slope, 2)
    N["t_intercept"] = dec(fit.intercept, 2)
    N["t_train_total"] = dec(sum(tr), 1)
    N["t_train_1"], N["t_train_10"] = dec(tr[0], 1), dec(tr[-1], 1)
    N["t_total"] = f"{float(dec(meta['total_execution_time_sec'], 1)):,.1f}"
    N["t_total_min"] = dec(meta["total_execution_time_sec"] / 60, 1)
    gm = {s: np.mean([t[f"{s}_time_sec"] for t in tm]) for s in SAMPLERS}
    for s in SAMPLERS:
        N[f"t_{s}"] = dec(gm[s], 1)
    N["t_ga7g_rel"] = dec((gm["ga7g"] / gm["ga7e"] - 1) * 100, 1)
    N["t_ga7h_rel"] = dec((gm["ga7h"] / gm["ga7e"] - 1) * 100, 1)
    N["gpu"] = meta["gpu_name"].replace("NVIDIA ", "")
    N["lr"] = f"{cfg['learning_rate']:g}"

    return (N, loss, mtab, ctab)


def tex_row(cells):
    return " & ".join(cells) + r" \\" + "\n"


def tables(N, loss, mtab, ctab):
    K = sorted(loss)
    t = "% Generated by make_numbers.py. Do not edit.\n"
    t += "\\begin{tabular}{r" + "c" * 10 + "c}\n\\toprule\n"
    t += tex_row(["Run"] + [str(N_e) for N_e in range(51, 61)] + ["Mean"])
    t += "\\midrule\n"
    for k in K:
        cells = [str(k)] + [dec(v, 4) for v in loss[k]] + [""] * (10 - len(loss[k])) + [dec(loss[k].mean(), 4)]
        cells[1] = "\\textbf{" + cells[1] + "}"
        t += tex_row(cells)
    t += "\\bottomrule\n\\end{tabular}\n"
    out = {"table_loss.tex": t}

    t = "% Generated by make_numbers.py. Do not edit.\n"
    t += "\\begin{tabular}{lcc}\n\\toprule\n"
    t += tex_row(["Estimate", "SD (\\%)", "95\\% interval"])
    t += "\\midrule\n"
    t += tex_row([f"Frozen checkpoint, {N['n_seeds']} seeds", N["seed_rel"], f"{N['seed_rel_lo']} to {N['seed_rel_hi']}"])
    t += tex_row(["Formula, per-image draws", N["formula_rel"], "---"])
    t += tex_row([f"Run's {N['n_runs']} first epochs", N["first_rel"], f"{N['first_rel_lo']} to {N['first_rel_hi']}"])
    t += "\\bottomrule\n\\end{tabular}\n"
    out["table_noise.tex"] = t

    t = "% Generated by make_numbers.py. Do not edit.\n"
    t += "\\setlength{\\tabcolsep}{3.5pt}\n\\begin{tabular}{lccccccc}\n\\toprule\n"
    t += tex_row(["", "\\multicolumn{3}{c}{Across models}", "\\multicolumn{2}{c}{With epoch}", "\\multicolumn{2}{c}{Samplers}"])
    t += "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\n"
    t += tex_row(["Statistic", "$F$", "$p$", "Share", "$\\rho$", "$p$", "$F$", "$p$"])
    t += "\\midrule\n"
    for r in mtab:
        t += tex_row(list(r))
    t += "\\bottomrule\n\\end{tabular}\n"
    out["table_models.tex"] = t

    t = "% Generated by make_numbers.py. Do not edit.\n"
    t += "\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{cccccc}\n\\toprule\n"
    t += tex_row(["Epoch", "Red", "Blue", "Brightness", "Blue $-$ red", "Bluer than red"])
    t += "\\midrule\n"
    for r in ctab:
        t += tex_row(list(r))
    t += "\\bottomrule\n\\end{tabular}\n"
    out["table_color.tex"] = t
    return out


def main():
    res = compute()
    N = res[0]
    T = tables(*res)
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
