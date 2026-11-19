# make_numbers.py
# Writes the numbers and tables used by main.tex from the committed result files, so that the
# numbers in the paper are not typed by hand. The exceptions are listed in the paper's
# "Reproducing the results" section.
#
# Inputs (relative to the project folder):
#   hw9_results_exp_20260226_180954/data/metrics.csv     the February grid (961 runs)
#   hw9_results_colab_t4/                               the November T4 rerun (controls, guidance 7.5, refills)
#   hw9_results_convergence/run/                        the follow-up run's records (units/*.json, DONE.json)
#   hw9_results_convergence/analysis/                   the follow-up's analysis tables and predictions.json
#
# Outputs (in paper/): numbers.tex, table_arms.tex, table_predictions.tex, table_settled.tex,
# table_assignment.tex, table_grid.tex
#
# Usage (from the project folder or from paper/):
#     python paper/make_numbers.py

import glob
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
GRID = ROOT / "hw9_results_exp_20260226_180954"
T4 = ROOT / "hw9_results_colab_t4"
RUN = ROOT / "hw9_results_convergence/run"
AN = ROOT / "hw9_results_convergence/analysis"
ALL, DEN = "all steps (0 to 30)", "steps 3 to 30"


def dec(x, places):
    q = Decimal(1).scaleb(-places)
    s = str(Decimal(repr(round(float(x), 10))).quantize(q, rounding=ROUND_HALF_UP))
    return "0" + s[2:] if s.startswith("-0") and float(s) == 0 else s


def sgn(x, places):
    """Signed value for the text: a minus sign in math mode."""
    s = dec(x, places)
    return "$-$" + s[1:] if s.startswith("-") else s


def thou(n):
    return f"{int(n):,}"


def linfit(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    slope, icpt = np.polyfit(x, y, 1)
    return icpt, slope, np.corrcoef(x, y)[0, 1]


def compute():
    N = {}
    # ------------------------------------------------------------------ the February grid
    g = pd.read_csv(GRID / "data/metrics.csv")
    st, gu = g["num_inference_steps"], g["guidance_scale"]
    den = g[st >= 3]
    N["grid_n"] = thou(len(g))
    N["grid_noise_n"] = str(int((st < 3).sum()))
    N["grid_noise_pct"] = dec(100 * (st < 3).mean(), 1)
    N["grid_den_n"] = str(len(den))
    N["grid_gen_s"] = f"{g['generation_time_sec'].sum():,.1f}"
    N["grid_gen_min"] = dec(g["generation_time_sec"].sum() / 60, 1)
    icpt, slope, r = linfit(st, g["generation_time_sec"])
    N["time_icpt"], N["time_slope"], N["time_r"] = dec(icpt, 3), dec(slope, 3), dec(r, 3)
    N["time_r_den"] = dec(linfit(den["num_inference_steps"], den["generation_time_sec"])[2], 3)
    tm = g.groupby("num_inference_steps")["generation_time_sec"].mean()
    N["time_s0"], N["time_s30"] = dec(tm.loc[0], 2), dec(tm.loc[30], 2)
    g0 = g[gu == 0].set_index("num_inference_steps")["saturation_pct"]
    for s in (0, 1, 2):
        N[f"g0_clip_s{s}"] = dec(g0.loc[s], 2)
    N["g0_clip_den_max"] = dec(g0.loc[3:].max(), 2)
    N["g0_noise_share"] = dec(100 * g0.loc[:2].sum() / g0.sum(), 1)
    sm = g.groupby("num_inference_steps")[["saturation_pct", "entropy"]].mean()
    for s in (0, 1, 2, 3):
        N[f"sm_clip{s}"] = dec(sm.loc[s, "saturation_pct"], 2)
        N[f"sm_ent{s}"] = dec(sm.loc[s, "entropy"], 2)
    late = sm.loc[10:30, "saturation_pct"]
    N["sm_clip_late_lo"], N["sm_clip_late_hi"] = dec(late.min(), 1), dec(late.max(), 1)
    N["sm_clip_late_hi_at"] = str(int(late.idxmax()))

    # grid statistics, all runs and steps 3 to 30 (the analysis's tables)
    bg = pd.read_csv(AN / "grid_report_by_guidance.csv")
    cr = pd.read_csv(AN / "grid_report_correlations.csv")
    cv = pd.read_csv(AN / "grid_report_sensitivity.csv")

    def byg(rows, gval, col):
        return bg[(bg["rows"] == rows) & (bg["guidance"] == gval)][col].iloc[0]

    def corr(a, b, rows):
        m = cr[((cr["a"] == a) & (cr["b"] == b)) | ((cr["a"] == b) & (cr["b"] == a))]
        return m[rows].iloc[0]

    def cvv(metric, rows, which):
        return cv[(cv["rows"] == rows) & (cv["metric"] == metric)][which].iloc[0]

    for tag, rows in (("all", ALL), ("den", DEN)):
        N[f"g0_clip_{tag}"] = dec(byg(rows, 0.0, "saturation_pct"), 2)
        N[f"g0_std_{tag}"] = dec(byg(rows, 0.0, "std_pixel"), 3)
        N[f"g30_clip_{tag}"] = dec(byg(rows, 30.0, "saturation_pct"), 1)
        N[f"g30_std_{tag}"] = dec(byg(rows, 30.0, "std_pixel"), 3)
        N[f"ent_g15_{tag}"] = dec(byg(rows, 15.0, "entropy"), 2)
        N[f"ent_g30_{tag}"] = dec(byg(rows, 30.0, "entropy"), 2)
        e = bg[bg["rows"] == rows].set_index("guidance")["entropy"]
        N[f"ent_max_{tag}"], N[f"ent_max_at_{tag}"] = dec(e.max(), 2), dec(e.idxmax(), 0)
        for key, a, b in (("st_clip", "num_inference_steps", "saturation_pct"),
                          ("st_ent", "num_inference_steps", "entropy"),
                          ("gu_clip", "guidance_scale", "saturation_pct"),
                          ("gu_std", "guidance_scale", "std_pixel"),
                          ("gu_ent", "guidance_scale", "entropy"),
                          ("clip_ent", "saturation_pct", "entropy"),
                          ("gu_time", "guidance_scale", "generation_time_sec")):
            N[f"r_{key}_{tag}"] = sgn(corr(a, b, rows), 3)
        for key, metric in (("clip", "saturation_pct"), ("ent", "entropy"), ("mean", "mean_pixel"),
                            ("std", "std_pixel")):
            N[f"cv_{key}_st_{tag}"] = dec(cvv(metric, rows, "cv_of_step_means_pct"), 1)
            N[f"cv_{key}_gu_{tag}"] = dec(cvv(metric, rows, "cv_of_guidance_means_pct"), 1)
    N["ent_drop_all"] = dec(byg(ALL, 15.0, "entropy") - byg(ALL, 30.0, "entropy"), 2)

    # the assignment cases: February at guidance 7 and 8, November T4 at 7.5 and 0
    a = pd.read_csv(T4 / "assignment/data/metrics.csv")

    def row(df, s, gv):
        return df[(df["num_inference_steps"] == s) & (df["guidance_scale"] == gv)].iloc[0]

    cases = []
    for s, gv, src in ((30, 7.0, "g"), (10, 7.0, "g"), (30, 8.0, "g"), (10, 8.0, "g"),
                       (30, 7.5, "t"), (10, 7.5, "t"), (30, 0.0, "t"), (10, 0.0, "t")):
        rr = row(g if src == "g" else a, s, gv)
        k = f"as_{s}_{dec(gv, 1).replace('.', '')}"
        N[k + "_clip"] = dec(rr["saturation_pct"], 4 if (gv == 0 and s == 30) else 2)
        N[k + "_std"] = dec(rr["std_pixel"], 3)
        N[k + "_ent"] = dec(rr["entropy"], 2)
        N[k + "_time"] = dec(rr["generation_time_sec"], 2)
        cases.append((s, gv, src, k))
    r30 = row(a, 30, 0.0)
    N["as_30_00_range"] = dec(r30["dynamic_range"], 2)
    N["as_30_00_color"] = dec(r30["colorfulness"], 3)
    N["as_30_75_color"] = dec(row(a, 30, 7.5)["colorfulness"], 3)
    N["as_10_75_color"] = dec(row(a, 10, 7.5)["colorfulness"], 3)
    N["as_30_75_range"] = dec(row(a, 30, 7.5)["dynamic_range"], 1)
    N["g8_gap"] = dec(row(g, 30, 8.0)["saturation_pct"] - row(g, 10, 8.0)["saturation_pct"], 2)
    N["as_30_00_time_feb"] = dec(row(g, 30, 0.0)["generation_time_sec"], 2)
    for s in (10, 30):
        feb0 = row(g, s, 0.0)
        same = all(abs(feb0[c] - row(a, s, 0.0)[c]) < 1e-9 for c in ("mean_pixel", "std_pixel", "saturation_pct",
                                                                      "dynamic_range", "colorfulness", "entropy"))
        assert same, f"guidance 0 at {s} steps should match February"

    # ------------------------------------------------------------------ the November T4 rerun
    done = json.load(open(T4 / "DONE.json"))
    N["t4_units"] = str(done["units_total"])
    N["t4_wall"] = str(int(done["wall_seconds"]))
    N["t4_controls"] = str(done["units"]["controls"])
    N["t4_controls_same"] = str(done["controls_byte_identical"])
    N["t4_fill"] = str(done["units"]["fill"])
    N["t4_fill_same"] = str(done["metrics_identical"]["fill"]["identical"])
    N["grid_feb_n"] = str(len(g) - done["units"]["fill"])
    fill = pd.read_csv(T4 / "fill/data/metrics.csv")
    m = fill.merge(g, on=["num_inference_steps", "guidance_scale"], suffixes=("", "_feb"))
    cols = ["mean_pixel", "std_pixel", "saturation_pct", "dynamic_range", "colorfulness", "entropy"]
    N["t4_fill_maxdiff"] = f"{max((m[c] - m[c + '_feb']).abs().max() for c in cols):.0e}".replace("e-0", "e-")
    # "differ by at most": the largest difference, rounded up at the files' six decimals (after removing float noise)
    raw = max((m[c] - m[c + "_feb"]).abs().max() for c in cols)
    ub = Decimal(repr(round(float(raw), 10))).quantize(Decimal("0.000001"), rounding="ROUND_CEILING")
    assert raw <= float(ub) + 1e-12
    N["t4_fill_maxdiff_ub"] = str(ub)

    # ------------------------------------------------------------------ the follow-up run
    d = json.load(open(RUN / "DONE.json"))
    for arm in ("pndm-leading", "pndm-trailing", "ddim-leading", "ddim-trailing", "noise"):
        N["arm_" + arm.replace("-", "_")] = thou(d["units"][arm])
    N["conv_n"] = thou(d["units_total"])
    N["conv_wall"] = thou(d["wall_seconds"])
    N["conv_min"] = dec(d["wall_seconds"] / 60, 1)
    N["conv_passes"] = thou(d["unet_passes"])
    N["conv_pass_s"] = f"{d['seconds_per_unet_pass']:.4f}"
    N["t4_over_a10"] = dec(slope / d["seconds_per_unet_pass"], 1)
    units = pd.DataFrame([json.load(open(f)) for f in sorted(glob.glob(str(RUN / "units/*.json")))])
    pl = units[units["arm"] == "pndm-leading"]
    i2, s2, r2 = linfit(pl["steps"], pl["seconds"])
    N["a10_icpt"], N["a10_slope"], N["a10_r"] = dec(i2, 3), dec(s2, 4), dec(r2, 4)
    N["vram"] = thou(d["sessions"][0]["gpu"]["memory"].split()[0])
    # timesteps (Table I)
    ts = {}
    for arm in ("pndm-leading", "pndm-trailing", "ddim-leading", "ddim-trailing"):
        for n in (1, 2, 3, 10):
            u = json.load(open(RUN / f"units/{arm}_p0_s42_g07.5_n{n:03d}.json"))
            ts[(arm, n)] = (u["timesteps"], u["unet_passes"])
    # guidance 0: the four prompts' records agree in file size and pixel statistics
    z = units[(units["guidance"] == 0) & (units["arm"] != "noise")].copy()
    z["size"] = z["files"].map(lambda f: [v for k, v in f.items() if k.endswith(".png")][0])
    for c in ("mean_pixel", "std_pixel", "saturation_pct", "entropy"):
        z[c] = z["metrics"].map(lambda m: m[c])
    groups = z.groupby(["arm", "seed", "steps"])
    N["g0_groups"] = str(len(groups))
    N["g0_groups_same"] = str(sum(len(gg) == 4 and all(gg[c].nunique() == 1 for c in ("size", "mean_pixel", "std_pixel", "saturation_pct", "entropy")) for _, gg in groups))

    # ------------------------------------------------------------------ predictions
    P = {p["id"]: p for p in json.load(open(AN / "predictions.json"))}
    other = lambda p: list(P[p]["other_judges"].values())[0]
    N["held_n"] = str(sum(P[i]["held"] for i in P))
    m1, o1 = P[1]["measured"], other(1)["measured"]
    for n in (1, 2, 3):
        N[f"p1_n{n}"] = sgn(m1[f"gap_n{n}"]["median"], 2)
        N[f"p1_n{n}_k"] = str(m1[f"gap_n{n}"]["k_positive"])
        N[f"p1_n{n}_laion"] = sgn(o1[f"gap_n{n}"]["median"], 2)
    N["p1_within3"] = str(min(m1["gap_n1"]["k_within_3"], m1["gap_n2"]["k_within_3"], o1["gap_n1"]["k_within_3"], o1["gap_n2"]["k_within_3"]))
    N["p1_atleast5"] = str(min(m1["gap_n3"]["k_at_least_5"], o1["gap_n3"]["k_at_least_5"]))
    N["p1_n3_lo"] = dec(min(m1["gap_n3"]["per_prompt_median"].values()), 1)
    N["p1_n3_hi"] = dec(max(m1["gap_n3"]["per_prompt_median"].values()), 1)
    m2, o2 = P[2]["measured"], other(2)["measured"]
    for sch in ("pndm", "ddim"):
        x, y = m2[sch]["n2_trailing_minus_leading"], o2[sch]["n2_trailing_minus_leading"]
        N[f"p2_{sch}"] = dec(x["median"], 2)
        N[f"p2_{sch}_lo"], N[f"p2_{sch}_hi"] = dec(x["ci95"][0], 2), dec(x["ci95"][1], 2)
        N[f"p2_{sch}_k"] = str(x["k_positive"])
        N[f"p2_{sch}_laion"], N[f"p2_{sch}_laion_k"] = dec(y["median"], 2), str(y["k_positive"])
        x1, y1 = m2[sch]["n1_trailing_minus_noise"], o2[sch]["n1_trailing_minus_noise"]
        N[f"p2_{sch}_n1"], N[f"p2_{sch}_n1_k"] = dec(x1["median"], 2), str(x1["k_positive"])
        N[f"p2_{sch}_n1_laion"], N[f"p2_{sch}_n1_laion_k"] = dec(y1["median"], 2), str(y1["k_positive"])
        for pi in "0123":
            N[f"p2_{sch}_n1_p{pi}"] = sgn(x1["per_prompt_median"][pi], 2)
        lo_p = min(x["per_prompt_median"].values())
        N[f"p2_{sch}_p_lo"] = sgn(lo_p, 2)
    m3, o3 = P[3]["measured"], other(3)["measured"]
    for sch in ("pndm", "ddim"):
        x, y = m3[sch]["trailing_minus_leading"], o3[sch]["trailing_minus_leading"]
        N[f"p3_{sch}"], N[f"p3_{sch}_within1"] = sgn(x["median"], 2), str(x["k_within_1"])
        N[f"p3_{sch}_cos"] = dec(m3[sch]["median_cos"], 3)
        N[f"p3_{sch}_laion"], N[f"p3_{sch}_laion_within1"] = sgn(y["median"], 2), str(y["k_within_1"])
        N[f"p3_{sch}_laion_cos"] = dec(o3[sch]["median_cos"], 3)
        pp = x["per_prompt_median"].values()
        N[f"p3_{sch}_p_lo"], N[f"p3_{sch}_p_hi"] = sgn(min(pp), 2), sgn(max(pp), 2)
    m4, o4 = P[4]["measured"], other(4)["measured"]
    N["p4_nc"], N["p4_np"] = dec(m4["median_N_c"], 0), dec(m4["median_N_p"], 0)
    N["p4_nc_laion"] = dec(o4["median_N_c"], 0)
    cal = m4["calibration_at_7.5_50_steps"]
    for kind, tag in (("same prompt, other seed", "seed"), ("other prompt, same seed", "prompt")):
        N[f"cal_{tag}_n"] = str(cal[kind]["n"])
        for meas, mk in (("clip_cos", "clip"), ("laion_cos", "laion"), ("ssim", "ssim")):
            for stat in ("median", "min", "max"):
                N[f"cal_{tag}_{mk}_{stat}"] = dec(cal[kind][meas][stat], 3)
    N["thr_pos_clip"] = dec(m4["threshold_position"]["cos"], 2)
    N["thr_pos_laion"] = dec(o4["threshold_position"]["cos"], 2)
    N["thr_pos_ssim"] = dec(m4["threshold_position"]["ssim"], 2)
    m5, o5 = P[5]["measured"], other(5)["measured"]
    N["p5_low"], N["p5_high"] = dec(m5["median_N_c_g4_7.5"], 0), dec(m5["median_N_c_g20_30"], 0)
    N["p5_low_clip"], N["p5_high_clip"] = dec(o5["median_N_c_g4_7.5"], 0), dec(o5["median_N_c_g20_30"], 0)
    m6, o6 = P[6]["measured"], other(6)["measured"]
    N["p6_gsat"], N["p6_gsat_clip"] = dec(m6["median_G_sat"], 0), dec(o6["median_G_sat"], 0)
    N["p6_g12"], N["p6_g30"] = dec(m6["median_score_g12"], 2), dec(m6["median_score_g30"], 2)
    N["p6_g12_clip"], N["p6_g30_clip"] = dec(o6["median_score_g12"], 2), dec(o6["median_score_g30"], 2)
    m7, o7 = P[7]["measured"], other(7)["measured"]
    N["p7_shared"], N["p7_identical"] = str(m7["shared_settings"]), str(m7["pixel_identical"])
    N["p7_cos"], N["p7_mad"], N["p7_cos_laion"] = dec(m7["median_cos"], 4), dec(m7["median_mad"], 2), dec(o7["median_cos"], 4)
    bf = m7["by_grid_folder"]
    N["p7_feb_n"], N["p7_fill_n"] = str(bf["february-run"]["settings"]), str(bf["colab-refill"]["settings"])
    N["p7_feb_mad"], N["p7_fill_mad"] = dec(bf["february-run"]["median_mad"], 2), dec(bf["colab-refill"]["median_mad"], 2)

    # ------------------------------------------------------------------ settling and calibration tables
    S = pd.read_csv(AN / "settled_steps.csv")
    settled = []
    for gv, dd in S.groupby("guidance"):
        settled.append((gv, [dd[c].median() for c in ("content_settled_step_clip_or_50", "content_settled_step_laion_or_50", "pixels_settled_step_or_50")],
                        [int(dd[c].isna().sum()) for c in ("content_settled_step_clip", "content_settled_step_laion", "pixels_settled_step")]))
    for gv, gt in ((0.0, "0"), (2.0, "2")):
        N[f"nc_g{gt}_clip"] = dec(S[S["guidance"] == gv]["content_settled_step_clip_or_50"].median(), 0)
    s75 = S[S["guidance"] == 7.5]
    N["nc75_never_clip"] = str(int(s75["content_settled_step_clip"].isna().sum()))
    N["nc75_never_laion"] = str(int(s75["content_settled_step_laion"].isna().sum()))
    N["np75_never"] = str(int(s75["pixels_settled_step"].isna().sum()))
    N["np75_min"] = dec(s75["pixels_settled_step"].min(), 0)
    nc = sorted(s75["content_settled_step_clip"].dropna())
    N["nc75_clip_lo"], N["nc75_clip_hi"] = dec(nc[0], 0), dec(nc[-1], 0)
    hi = S[S["guidance"].isin([20.0, 30.0])]
    N["nc_hi_never"] = str(int(hi["content_settled_step_clip"].isna().sum()))
    N["nc_hi_never_laion"] = str(int(hi["content_settled_step_laion"].isna().sum()))
    N["nc_hi_n"] = str(len(hi))
    N["nc12_never_clip"] = str(int(S[S["guidance"] == 12.0]["content_settled_step_clip"].isna().sum()))
    C = pd.read_csv(AN / "calibration_50_steps.csv")
    o = C[C["kind"] == "same prompt, other seed"]
    o75 = o[o["guidance"] == 7.5]
    N["cal75_pass_clip"] = str(int((o75["clip_cos"] >= 0.95).sum()))
    N["cal75_pass_laion"] = str(int((o75["laion_cos"] >= 0.95).sum()))
    N["cal75_pass_ssim"] = str(int((o75["ssim"] >= 0.90).sum()))
    N["cal_pass_clip_all"], N["cal_seed_all_n"] = str(int((o["clip_cos"] >= 0.95).sum())), str(len(o))
    g0p = C[(C["guidance"] == 0) & (C["kind"] == "other prompt, same seed")]
    N["g0_cal_n"] = str(len(g0p))
    assert (g0p["clip_cos"] > 0.99999).all() and (g0p["ssim"] > 0.99999).all() and (g0p["mad"] == 0).all()
    T = pd.read_csv(AN / "to_50_steps.csv")
    tp = T[T["arm"] == "pndm-leading"].groupby(["guidance", "steps"])[["clip_cos", "laion_cos", "ssim"]].median()
    for gv, gt in ((2.0, "2"), (7.5, "75"), (12.0, "12"), (30.0, "30")):
        for s in (3, 10, 20, 30):
            N[f"to50_g{gt}_n{s}_clip"] = dec(tp.loc[(gv, s), "clip_cos"], 3)
            N[f"to50_g{gt}_n{s}_ssim"] = dec(tp.loc[(gv, s), "ssim"], 3)
    for s in (10, 30):
        N[f"to50_g75_n{s}_laion"] = dec(tp.loc[(7.5, s), "laion_cos"], 3)

    # ------------------------------------------------------------------ guidance saturation and scores
    GS = pd.read_csv(AN / "guidance_saturation.csv")
    N["gsat_laion_lo"], N["gsat_laion_hi"] = dec(GS["g_sat_laion"].min(), 0), dec(GS["g_sat_laion"].max(), 0)
    N["gsat_clip_hi"] = dec(GS["g_sat_clip"].max(), 0)
    SC = pd.read_csv(AN / "scores.csv")
    s50 = SC[(SC["arm"] == "pndm-leading") & (SC["steps"] == 50)]
    med = s50.groupby("guidance")[["clip_score", "laion_score"]].median()
    for gv in med.index:
        N[f"s50_g{dec(gv, 1).replace('.', '_')}_clip"] = dec(med.loc[gv, "clip_score"], 2)
        N[f"s50_g{dec(gv, 1).replace('.', '_')}_laion"] = dec(med.loc[gv, "laion_score"], 2)
    N["s50_peak_laion"] = dec(med["laion_score"].idxmax(), 0)
    N["s50_peak_clip"] = dec(med["clip_score"].idxmax(), 1)
    # "stays within ... of its highest from guidance 2 to 12": both judges' maxima lie in that range; rounded up
    band = med[(med.index >= 2) & (med.index <= 12)]
    assert med["laion_score"].idxmax() in band.index and med["clip_score"].idxmax() in band.index
    raw = max(band[j].max() - band[j].min() for j in ("clip_score", "laion_score"))
    ub = Decimal(repr(round(float(raw), 10))).quantize(Decimal("0.01"), rounding="ROUND_CEILING")
    assert raw <= float(ub)
    N["s50_flat_ub"] = str(ub)
    per = s50.groupby(["prompt_index", "guidance"])["laion_score"].median().unstack()
    N["p3_laion_g30"], N["p3_laion_g12"] = dec(per.loc[3, 30.0], 2), dec(per.loc[3, 12.0], 2)
    N["n_prompts_fall"] = str(int((per[30.0] < per[12.0]).sum()))
    perc = s50.groupby(["prompt_index", "guidance"])["clip_score"].median().unstack()
    N["n_prompts_fall_clip"] = str(int((perc[30.0] < perc[12.0]).sum()))
    # guidance 0 at 50 steps against each pair's own decoded-noise score
    z50 = s50[s50["guidance"] == 0]
    for j in ("clip", "laion"):
        d = z50[f"{j}_score"] - z50[f"{j}_noise_baseline"]
        N[f"g0_vs_noise_{j}"] = sgn(d.median(), 2)
        N[f"g0_below_noise_{j}"] = str(int((d < 0).sum()))
    # pairs at least 3 points (Prediction 1's noise band) above the noise
    for sch in ("pndm", "ddim"):
        t1 = SC[(SC["arm"] == f"{sch}-trailing") & (SC["steps"] == 1) & (SC["guidance"] == 7.5)]
        N[f"p2_{sch}_n1_k3"] = str(int(((t1["clip_score"] - t1["clip_noise_baseline"]) >= 3).sum()))
        N[f"p2_{sch}_n1_laion_k3"] = str(int(((t1["laion_score"] - t1["laion_noise_baseline"]) >= 3).sum()))
    dl2 = SC[(SC["arm"] == "ddim-leading") & (SC["steps"] == 2) & (SC["guidance"] == 7.5)]
    N["ddim_lead2_clip"] = dec((dl2["clip_score"] - dl2["clip_noise_baseline"]).median(), 2)
    N["ddim_lead2_laion"] = dec((dl2["laion_score"] - dl2["laion_noise_baseline"]).median(), 2)
    N["ddim_lead2_k"] = str(int(((dl2["clip_score"] - dl2["clip_noise_baseline"]) > 0).sum()))
    N["ddim_lead2_k3"] = str(int(((dl2["clip_score"] - dl2["clip_noise_baseline"]) > 3).sum()))
    N["ddim_lead2_k3_laion"] = str(int(((dl2["laion_score"] - dl2["laion_noise_baseline"]) > 3).sum()))
    base = SC.groupby(["prompt_index", "seed"])[["clip_noise_baseline", "laion_noise_baseline"]].first()
    N["noise_clip"], N["noise_laion"] = dec(base["clip_noise_baseline"].median(), 2), dec(base["laion_noise_baseline"].median(), 2)

    # the February grid scored with both judges
    GSC = pd.read_csv(AN / "grid_scores.csv")
    N["grid_feb_test_n"] = str(int((GSC["source"] == "february-test-run").sum()))
    gd = GSC[GSC["steps"] >= 3]
    u0 = gd[gd["guidance"] == 0]
    N["gs_g0_clip"], N["gs_g0_laion"] = dec(u0["clip_score"].mean(), 2), dec(u0["laion_score"].mean(), 2)
    gg = gd[gd["guidance"] >= 1]
    mg = gg.groupby("guidance")[["clip_score", "laion_score"]].mean()
    N["gs_peak_clip"], N["gs_peak_laion"] = dec(mg["clip_score"].idxmax(), 0), dec(mg["laion_score"].idxmax(), 0)
    N["gs_peak_clip_v"], N["gs_peak_laion_v"] = dec(mg["clip_score"].max(), 2), dec(mg["laion_score"].max(), 2)
    N["gs_g30_clip"], N["gs_g30_laion"] = dec(mg.loc[30.0, "clip_score"], 2), dec(mg.loc[30.0, "laion_score"], 2)
    N["gs_r_judges"] = dec(gd[["clip_score", "laion_score"]].corr().iloc[0, 1], 3)
    # the same without guidance 0, whose 28 runs average near 5 under both judges
    N["gs_r_judges_g1"] = dec(gg[["clip_score", "laion_score"]].corr().iloc[0, 1], 3)
    GP = pd.read_csv(AN / "grid_step_pairs.csv")
    q = GP[GP["steps_from"] >= 10]
    N["gp_cos_below"] = dec(100 * (q["clip_cos"] < 0.95).mean(), 0)
    N["gp_ssim_below"] = dec(100 * (q["ssim"] < 0.90).mean(), 0)
    # prediction 7's tail
    V = pd.read_csv(AN / "grid_vs_this_run.csv")
    w = V.sort_values("mad", ascending=False).iloc[0]
    N["p7_max_mad"], N["p7_max_steps"], N["p7_max_g"], N["p7_max_cos"] = dec(w["mad"], 1), str(int(w["steps"])), dec(w["guidance"], 0), dec(w["clip_cos"], 3)
    # prediction 7 at guidance 12, 20, and 30: settings with a MAD above the prediction's bound of 3
    vh = V[V["guidance"] >= 12]
    N["p7_hi_n"], N["p7_hi_over3"] = str(len(vh)), str(int((vh["mad"] > 3).sum()))
    # spacing: similarity of trailing and leading images
    SP = pd.read_csv(AN / "spacing.csv")
    sp = SP[SP["guidance"] == 7.5].groupby(["scheduler", "steps"])[["clip_cos", "ssim"]].median()
    N["sp_cos_n1"] = dec(sp.loc[("pndm", 1), "clip_cos"], 2)
    N["sp_ssim_n1"] = dec(sp.loc[("pndm", 1), "ssim"], 2)
    N["sp_ssim_n10_pndm"], N["sp_ssim_n10_ddim"] = dec(sp.loc[("pndm", 10), "ssim"], 2), dec(sp.loc[("ddim", 10), "ssim"], 2)
    return N, cases, ts, settled


def tex_row(cells):
    return " & ".join(cells) + r" \\"


def tables(N, cases, ts, settled):
    T = {}
    # Table I: arms and timesteps
    def tl(arm, n):
        t, p = ts[(arm, n)]
        if len(t) <= 4:
            s = ", ".join(str(x) for x in t)
        else:
            s = f"{t[0]}, {t[1]}, \\ldots, {t[-1]}"
        return f"{s} ({p})"
    lines = [r"\begin{tabular}{@{}r l l l l@{}}", r"\toprule",
             tex_row(["$N$", "PNDM lead.", "PNDM trail.", "DDIM lead.", "DDIM trail."]), r"\midrule"]
    for n in (1, 2, 3, 10):
        lines.append(tex_row([str(n)] + [tl(a, n) for a in ("pndm-leading", "pndm-trailing", "ddim-leading", "ddim-trailing")]))
    lines += [r"\midrule",
              tex_row(["Images", N["arm_pndm_leading"], N["arm_pndm_trailing"], N["arm_ddim_leading"], N["arm_ddim_trailing"]]),
              r"\bottomrule", r"\end{tabular}"]
    T["table_arms.tex"] = "\n".join(lines) + "\n"

    # Table II: the predictions
    rows = [
        ("1", r"PNDM leading: $N{=}1, 2$ within 3 of noise; $N{=}3$ at least 5 above",
         f"{N['p1_n1']}, {N['p1_n2']}, {N['p1_n3']}", f"{N['p1_n1_laion']}, {N['p1_n2_laion']}, {N['p1_n3_laion']}", "Held"),
        ("2", r"$N{=}2$: trailing beats leading by $\geq 5$, interval above 0 (PNDM, DDIM); $N{=}1$ trailing $\geq 3$ above noise",
         f"{N['p2_pndm']}, {N['p2_ddim']}; {N['p2_pndm_n1']}, {N['p2_ddim_n1']}",
         f"{N['p2_pndm_laion']}, {N['p2_ddim_laion']}; {N['p2_pndm_n1_laion']}, {N['p2_ddim_n1_laion']}", "Held"),
        ("3", r"$N{=}10$: $|$median(trailing $-$ leading)$| < 1$ and median image cosine $\geq 0.90$ (both schedulers)",
         f"{N['p3_pndm']}, {N['p3_ddim']}; {N['p3_pndm_cos']}, {N['p3_ddim_cos']}",
         f"{N['p3_pndm_laion']}, {N['p3_ddim_laion']}; {N['p3_pndm_laion_cos']}, {N['p3_ddim_laion_cos']}", "Held, at the edge"),
        ("4", r"$N_c \leq 15$ and $N_p \geq 25$", f"{N['p4_nc']}, {N['p4_np']}", f"{N['p4_nc_laion']}, {N['p4_np']}", "Did not hold"),
        ("5", r"$N_c$ at guidance 20, 30 at least 5 steps later than at 4, 7.5",
         f"{N['p5_low_clip']} $\\to$ {N['p5_high_clip']}", f"{N['p5_low']} $\\to$ {N['p5_high']}*", "Held"),
        ("6", r"At 50 steps, $G_\mathrm{sat}$ in $[4, 12]$; score at 30 at most 1 above score at 12",
         f"{N['p6_gsat_clip']}; {N['p6_g30_clip']} vs. {N['p6_g12_clip']}", f"{N['p6_gsat']}; {N['p6_g30']} vs. {N['p6_g12']}*", "Held, at the edge"),
        ("7", N["p7_shared"] + r" settings shared with the grid: none identical; median cosine $\geq 0.99$; median MAD $\leq 3$",
         f"{N['p7_identical']}; {N['p7_cos']}; {N['p7_mad']}", f"{N['p7_identical']}; {N['p7_cos_laion']}; {N['p7_mad']}", "Held"),
    ]
    lines = [r"\begin{tabular}{@{}c p{0.36\textwidth} p{0.17\textwidth} p{0.17\textwidth} p{0.11\textwidth}@{}}", r"\toprule",
             tex_row(["\\#", "Prediction (guidance 7.5 unless stated)", "OpenAI judge", "LAION judge", "Verdict"]), r"\midrule"]
    for r in rows:
        lines.append(tex_row(list(r)))
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_predictions.tex"] = "\n".join(lines) + "\n"

    # Table III: settled steps by guidance
    gl = [dec(gv, 1).rstrip("0").rstrip(".") for gv, _, _ in settled]
    lines = [r"\begin{tabular}{@{}l " + "r" * len(settled) + r"@{}}", r"\toprule",
             tex_row(["Guidance"] + gl), r"\midrule"]
    for i, lab in enumerate(["$N_c$, OpenAI", "$N_c$, LAION", "$N_p$, SSIM"]):
        lines.append(tex_row([lab] + [dec(m[i], 1).rstrip("0").rstrip(".") for _, m, _ in settled]))
    lines.append(r"\midrule")
    for i, lab in enumerate(["Never, OpenAI", "Never, LAION", "Never, SSIM"]):
        lines.append(tex_row([lab] + [str(nv[i]) for _, _, nv in settled]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_settled.tex"] = "\n".join(lines) + "\n"

    # Table IV: the assignment cases
    lines = [r"\begin{tabular}{@{}r r l r r r r@{}}", r"\toprule",
             tex_row(["Steps", "Guid.", "Run", "Clipped (\\%)", "Std", "Entropy", "Time (s)"]), r"\midrule"]
    for i, (s, gv, src, k) in enumerate(cases):
        if i in (4, 6):
            lines.append(r"\midrule")
        run = "Feb." if src == "g" else "Nov."
        gtxt = dec(gv, 1).rstrip("0").rstrip(".")
        lines.append(tex_row([str(s), gtxt, run, N[k + "_clip"], N[k + "_std"], N[k + "_ent"], N[k + "_time"]]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_assignment.tex"] = "\n".join(lines) + "\n"

    # Table V: grid statistics, all runs and steps 3 to 30
    spec = [("Clipped share at guidance 0 (\\%)", "g0_clip"), ("Pixel std at guidance 0", "g0_std"),
            ("Clipped share at guidance 30 (\\%)", "g30_clip"), ("Pixel std at guidance 30", "g30_std"),
            ("Entropy at guidance 15 / 30 (bits)", None),
            ("$r$, steps vs. clipped share", "r_st_clip"), ("$r$, steps vs. entropy", "r_st_ent"),
            ("$r$, guidance vs. clipped share", "r_gu_clip"), ("$r$, guidance vs. pixel std", "r_gu_std"),
            ("$r$, guidance vs. entropy", "r_gu_ent"),
            ("CV, clipped share: steps / guidance (\\%)", "cv_clip"), ("CV, entropy: steps / guidance (\\%)", "cv_ent"),
            ("CV, mean pixel: steps / guidance (\\%)", "cv_mean")]
    lines = [r"\begin{tabular}{@{}l r r@{}}", r"\toprule",
             tex_row(["Quantity", f"All {N['grid_n']}", f"Steps 3--30 ({N['grid_den_n']})"]), r"\midrule"]
    for lab, k in spec:
        if k is None:
            cells = [f"{N['ent_g15_' + t]} / {N['ent_g30_' + t]}" for t in ("all", "den")]
        elif k.startswith("cv_"):
            cells = [f"{N[k + '_st_' + t]} / {N[k + '_gu_' + t]}" for t in ("all", "den")]
        else:
            cells = [N[f"{k}_{t}"] for t in ("all", "den")]
        lines.append(tex_row([lab] + cells))
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_grid.tex"] = "\n".join(lines) + "\n"
    return T


def main():
    N, *rest = compute()
    T = tables(N, *rest)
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
