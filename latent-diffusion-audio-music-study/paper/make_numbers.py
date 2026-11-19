# make_numbers.py
# Writes the numbers and tables used by main.tex from the committed result files, so that the
# numbers in the paper are not typed by hand. The exceptions are listed in the paper's
# "Reproducing the results" section: the values in TYPED below. Settings (checkpoints, defaults,
# sweep values) are read from hw15_scripts/implementation_scripts/kamp_hw15.py.
#
# Inputs (relative to the project folder):
#   hw15_experiments/consolidated_metrics.csv       every result row (210)
#   hw15_experiments/summary_statistics.json        row, clip, and audio-length counts
#   hw15_experiments/sweep_summary.csv              Exp 2 to 5 means per setting
#   hw15_experiments/sweep_tests.csv                Exp 2 to 5 tests, effect sizes, Holm
#   hw15_experiments/final_pipeline_comparison.csv  Exp 6 seed SDs
#   hw15_experiments/musicldm_rerun/                env.json, DONE.json, preflight.json, all_units.csv,
#                                                   analysis/report.json, analysis/per_clip.csv,
#                                                   analysis/april_per_clip.csv
#
# Outputs (in paper/): numbers.tex, table_pipelines.tex, table_level.tex, table_sweeps.tex
#
# Usage (from the project folder or from paper/):
#     python paper/make_numbers.py

import ast
import csv
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from statistics import mean, median

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
EXP = ROOT / "hw15_experiments"
RERUN = EXP / "musicldm_rerun"
CODE = ROOT / "hw15_scripts/implementation_scripts/kamp_hw15.py"
PIPES = ["audioldm2", "audioldm", "musicldm"]
TAG = {"audioldm2": "a2", "audioldm": "a", "musicldm": "m"}
NAME = {"audioldm2": "AudioLDM 2", "audioldm": "AudioLDM", "musicldm": "MusicLDM"}
SWEEP = {"exp2_step_count": "st", "exp3_guidance_scale": "gd", "exp4_prompt_variation": "pr",
         "exp5_duration": "ln"}
PROMPT_ORDER = ["ambient_synth", "jazz_piano", "simple_music", "rock_guitar", "techno_baseline"]
PROMPT_LABEL = {"ambient_synth": "ambient", "jazz_piano": "jazz", "simple_music": "``Music''",
                "rock_guitar": "rock", "techno_baseline": "techno"}
SEEDS = ["42", "123", "456"]

# Typed. The pulse indicator on the analysis script's self-test signals, printed by
# `musicldm_rerun_analysis.py --selftest` (not saved in a committed file).
TYPED = {"pulse_click": "0.64", "pulse_noise": "0.07"}


def dec(x, places):
    q = Decimal(1).scaleb(-places)
    return str(Decimal(repr(round(float(x), 10))).quantize(q, rounding=ROUND_HALF_UP))


def comma(s):
    """Thousands separator for a formatted number (keeps the sign and the decimals)."""
    neg = s.startswith("-")
    s = s.lstrip("-")
    whole, _, frac = s.partition(".")
    whole = f"{int(whole):,}"
    out = whole + ("." + frac if frac else "")
    return ("-" if neg else "") + out


def tex(s):
    """A signed number for LaTeX: a leading minus becomes $-$."""
    return "$-$" + s[1:] if s.startswith("-") else s


def num(x, places, sign=False, thousands=True):
    s = dec(x, places)
    if thousands:
        s = comma(s)
    if sign and not s.startswith("-"):
        s = "+" + s
    return tex(s)


def pval(p):
    """p < 0.001 as a power of ten; below 0.1 to two significant figures; else two decimals."""
    p = float(p)
    if p < 0.001:
        m = f"{p:.1e}"
        mant, ex = m.split("e")
        return f"\\ensuremath{{{mant}\\times10^{{{int(ex)}}}}}"
    if p < 0.1:
        return str(Decimal(repr(p)).quantize(Decimal(1).scaleb(-(1 - Decimal(repr(p)).adjusted())),
                                             rounding=ROUND_HALF_UP))
    return dec(p, 2)


def fit(x, y):
    mx, my = mean(x), mean(y)
    sxx = sum((a - mx) ** 2 for a in x)
    b = sum((a - mx) * (c - my) for a, c in zip(x, y)) / sxx
    a = my - b * mx
    ss_res = sum((c - (a + b * q)) ** 2 for q, c in zip(x, y))
    ss_tot = sum((c - my) ** 2 for c in y)
    return a, b, 1 - ss_res / ss_tot


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pipeline_configs():
    tree = ast.parse(CODE.read_text())
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("PIPELINE_CONFIGS", "STEP_COUNT_VALUES", "GUIDANCE_SCALE_VALUES", "DURATION_VALUES",
                        "DEFAULT_SEEDS", "PROMPT_BANK"):
                out[name] = ast.literal_eval(node.value)
    return out


def setting_key(r, exp):
    if exp == "exp4_prompt_variation":
        return r["setting"]
    return float(r["setting"])


def compute():
    N = {}
    f = float
    cfg = pipeline_configs()
    cm = read(EXP / "consolidated_metrics.csv")
    summ = json.load(open(EXP / "summary_statistics.json"))
    ss = read(EXP / "sweep_summary.csv")
    stt = read(EXP / "sweep_tests.csv")
    fpc = {r["pipeline_id"]: r for r in read(EXP / "final_pipeline_comparison.csv")}
    env = json.load(open(RERUN / "env.json"))
    done = json.load(open(RERUN / "DONE.json"))
    pre = json.load(open(RERUN / "preflight.json"))
    rep = json.load(open(RERUN / "analysis/report.json"))
    pc = read(RERUN / "analysis/per_clip.csv")
    ap = read(RERUN / "analysis/april_per_clip.csv")

    # ---- design, from the code
    pcfg = cfg["PIPELINE_CONFIGS"]
    for p in PIPES:
        t = TAG[p]
        N[f"def_steps_{t}"] = str(pcfg[p]["default_steps"])
        N[f"def_len_{t}"] = dec(pcfg[p]["default_duration"], 0) if pcfg[p]["default_duration"] % 1 == 0 else str(pcfg[p]["default_duration"])
        N[f"def_gd_{t}"] = str(pcfg[p]["default_guidance"])
    N["rev_short"] = pcfg["musicldm"]["revision"][:7]
    assert pcfg["musicldm"]["revision"] == env["model"]["revision"]
    # Table I's checkpoints come from the code; its run dates are checked against the result rows
    for p in PIPES:
        assert {r["checkpoint"] for r in cm if r["pipeline"] == p} == {pcfg[p]["checkpoint"]}
        assert {r["timestamp"][:10] for r in cm if r["pipeline"] == p} == \
            {"2026-11-11" if p == "musicldm" else "2026-04-10"}

    # ---- counts
    N["n_rows"] = str(summ["rows"])
    N["n_rows_pipe"] = str(summ["rows_by_pipeline"]["musicldm"])
    assert len(set(summ["rows_by_pipeline"].values())) == 1
    N["n_distinct"] = str(summ["distinct_settings"])
    for p in PIPES:
        N[f"n_distinct_{TAG[p]}"] = str(summ["distinct_settings_by_pipeline"][p])
    N["audio_s_distinct"] = comma(dec(summ["audio_seconds_distinct_settings"], 1))
    N["audio_s_all"] = comma(dec(summ["audio_seconds_all_rows"], 1))
    N["n_csvs"] = str(summ["experiment_csvs"])
    re_ = summ["rows_by_experiment"]
    N["n_rows_exp7"] = str(re_["exp7_cross_pipeline"])
    N["n_rows_exp6"] = str(re_["exp6_seed_reproducibility"])
    assert all(re_[e] == 45 for e in SWEEP)
    N["n_rows_sweep"] = str(re_["exp2_step_count"])

    # ---- April sessions (timestamps are UTC)
    apr = [r for r in cm if r["timestamp"].startswith("2026-04")]
    ga = sorted(r["timestamp"] for r in apr if r["experiment"][:4] in ("exp1", "exp2", "exp3", "exp4"))
    gb = sorted(r["timestamp"] for r in apr if r["experiment"][:4] in ("exp5", "exp6", "exp7"))
    assert ga[-1] < gb[0]
    N["sessA_start"], N["sessA_end"] = ga[0][11:16], ga[-1][11:16]
    N["sessB_start"], N["sessB_end"] = gb[0][11:16], gb[-1][11:16]
    # the default-setting rows of Group A (Exp 2, 100 steps) against Group B's Exp 6 runs
    same, tot = 0, 0
    for p in ("audioldm2", "audioldm"):
        for s in SEEDS:
            a = [r for r in cm if r["experiment"] == "exp2_step_count" and r["pipeline"] == p and r["seed"] == s
                 and r["num_inference_steps"] == N[f"def_steps_{TAG[p]}"]][0]
            for b in (r for r in cm if r["experiment"] == "exp6_seed_reproducibility" and r["pipeline"] == p
                      and r["seed"] == s):
                tot += 1
                same += (a["waveform_rms"], a["spectral_centroid_hz"]) == (b["waveform_rms"], b["spectral_centroid_hz"])
    N["ab_same"], N["ab_tot"] = str(same), str(tot)

    # ---- rerun environment
    v = env["versions"]
    N["rr_torch"] = v["torch"].split("+")[0]
    N["rr_diffusers"] = v["diffusers"]
    N["rr_transformers"] = v["transformers"]
    N["rr_python"] = env["python"]
    N["rr_cuda"] = env["torch_cuda"]
    N["rr_mib"] = comma(env["nvidia_smi"].split(",")[-1].strip().split()[0])
    N["rr_units"] = str(done["units_done"])
    N["rr_rows"] = str(done["musicldm_rows"])
    N["rr_distinct"] = str(done["distinct_wavs_among_rows"])
    N["rr_wall"] = dec(done["wall_seconds_this_start"], 1)
    N["rr_gen"] = dec(done["generation_seconds_total"], 1)
    assert env["gpu"] == "NVIDIA A10" and env["started"].startswith("2026-11-11")

    # ---- the fix: embedding norms and the check clips
    tp, es = pre["techno_prompt"], pre["empty_string"]
    N["norm_techno"] = dec(tp["norm_without_fix"], 2)
    N["norm_empty"] = dec(es["norm_without_fix"], 2)
    N["normfix_techno"] = dec(tp["norm_with_fix"], 5)
    N["normfix_empty"] = dec(es["norm_with_fix"], 5)
    N["norm_cos"] = dec(min(tp["cosine_fixed_vs_unfixed"], es["cosine_fixed_vs_unfixed"]), 8)
    N["norm_maxdiff"] = dec(max(tp["max_abs_diff_fixed_vs_get_text_features"],
                                es["max_abs_diff_fixed_vs_get_text_features"]), 1)
    N["norm_ratio"] = dec(tp["norm_without_fix"], 1)
    ck = rep["checks"]
    N["c_ua_corr"] = dec(ck["unfixed_rerun_vs_april"]["correlation"], 4)
    N["c_ua_pct"] = dec(100 * ck["unfixed_rerun_vs_april"]["rms_of_difference_relative"], 2)
    N["c_32_corr"] = dec(ck["float32_vs_float16"]["correlation"], 4)
    N["c_32_pct"] = dec(100 * ck["float32_vs_float16"]["rms_of_difference_relative"], 2)
    N["c_uf_corr"] = dec(ck["unfixed_vs_fixed"]["correlation"], 3)
    N["c_uf_ratio"] = dec(ck["unfixed_vs_fixed"]["rms_of_difference_relative"], 2)
    N["c_min_corr"] = dec(rep["reproduction_check"]["min_correlation"], 2)
    N["c_max_pct"] = dec(100 * rep["reproduction_check"]["max_relative_difference"], 0)
    assert rep["reproduction_check"]["passed"]
    clip = {r["label"]: r for r in pc}
    uf, fx = clip["check_unfixed_default_seed42"], clip["ga22d_exp2_steps10_seed42"]
    for t, r in (("uf", uf), ("fx", fx)):
        N[f"k_{t}_rms"] = dec(r["rms"], 4)
        N[f"k_{t}_dbfs"] = num(r["rms_dbfs"], 1)
        N[f"k_{t}_lufs"] = num(r["lufs"], 1)
        N[f"k_{t}_cent"] = num(r["centroid_hz"], 0)
        N[f"k_{t}_peak"] = dec(r["peak"], 3)
    aprc = {r["label"]: r for r in ap}
    a42 = aprc["ga22d_exp2_steps10_seed42"]
    N["k_ap_rms"] = dec(a42["rms"], 4)
    N["k_ap_cent"] = num(a42["centroid_hz"], 0)
    # the same statistic as rr_min_rms_change for the GPU and library change alone (unfixed rerun clip against April)
    N["c_ua_rmschg"] = dec(100 * abs(f(uf["rms"]) - f(a42["rms"])) / f(a42["rms"]), 3)

    # ---- clipping, loudness, structure (distinct clips)
    rr = {}
    for r in pc:
        if r["label"].startswith("ga22d"):
            rr.setdefault(r["wav_sha256"], r)
    rr = list(rr.values())
    assert len(rr) == int(N["n_distinct_m"])
    N["rr_max_frac09"] = dec(100 * max(f(r["frac_ge_09"]) for r in rr), 1)
    assert max(f(r["frac_ge_09"]) for r in rr) == 0.0
    N["rr_max_peak"] = dec(max(f(r["peak"]) for r in rr), 3)
    am = [r for r in ap if r["pipeline"] == "musicldm"]
    g75 = [aprc[f"ga22d_exp3_guidance7p5_seed{s}"] for s in SEEDS]
    N["ap_g75_099_42"] = dec(100 * f(g75[0]["frac_ge_099"]), 1)
    N["ap_g75_099_lo"] = dec(100 * min(f(r["frac_ge_099"]) for r in g75), 1)
    N["ap_g75_099_hi"] = dec(100 * max(f(r["frac_ge_099"]) for r in g75), 1)
    N["ap_g75_09_lo"] = dec(100 * min(f(r["frac_ge_09"]) for r in g75), 1)
    N["ap_g75_09_hi"] = dec(100 * max(f(r["frac_ge_09"]) for r in g75), 1)
    assert all(f(r["peak"]) == 1.0 for r in g75)
    g50 = [aprc[f"ga22d_exp3_guidance5p0_seed{s}"] for s in SEEDS]
    N["ap_g50_099_lo"] = dec(100 * min(f(r["frac_ge_099"]) for r in g50), 1)
    N["ap_g50_099_hi"] = dec(100 * max(f(r["frac_ge_099"]) for r in g50), 1)
    N["ap_e7_techno_099"] = dec(100 * f(aprc["ga22d_exp7_techno_baseline_seed42"]["frac_ge_099"]), 1)
    N["ap_e7_jazz_099"] = dec(100 * f(aprc["ga22d_exp7_jazz_piano_seed42"]["frac_ge_099"]), 1)
    N["ap_max_099"] = dec(100 * max(f(r["frac_ge_099"]) for r in am), 1)
    # April clipping happened only at high guidance: the clips with any sample at |x| >= 0.99
    assert len(am) == int(N["n_distinct_m"])
    hit = [r["label"] for r in am if f(r["frac_ge_099"]) > 0]
    assert all(("guidance5p0" in x or "guidance7p5" in x or x.startswith("ga22d_exp7_")) for x in hit)
    assert all(f(aprc[x]["frac_ge_099"]) == 0 for x in aprc if "guidance1p0" in x or "guidance2p0" in x
               or "guidance3p5" in x)
    N["ap_n099"] = str(len(hit))
    # every April MusicLDM clip differs from its rerun clip: by file hash, and by RMS
    rrl = {r["label"]: r for r in pc}
    chg = []
    for r in am:
        q = rrl[r["label"]]
        assert r["sha"] != q["wav_sha256"]
        chg.append(abs(f(q["rms"]) - f(r["rms"])) / f(r["rms"]))
    N["rr_n_changed"] = str(len(chg))
    N["rr_min_rms_change"] = dec(100 * min(chg), 1)
    # level table: April clips of the three pipelines, then the rerun's MusicLDM clips
    groups = [("audioldm2", [r for r in ap if r["pipeline"] == "audioldm2"]),
              ("audioldm", [r for r in ap if r["pipeline"] == "audioldm"]),
              ("musicldm_apr", am), ("musicldm", rr)]
    lev = {}
    for key, rows in groups:
        t = {"audioldm2": "a2", "audioldm": "a", "musicldm_apr": "map", "musicldm": "m"}[key]
        lev[t] = rows
        N[f"lv_n_{t}"] = str(len(rows))
        N[f"lv_lufs_{t}"] = num(median(f(r["lufs"]) for r in rows), 1)
        N[f"lv_lufs_lo_{t}"] = num(min(f(r["lufs"]) for r in rows), 1)
        N[f"lv_lufs_hi_{t}"] = num(max(f(r["lufs"]) for r in rows), 1)
        N[f"lv_dbfs_{t}"] = num(mean(f(r["rms_dbfs"]) for r in rows), 1)
        N[f"lv_clip_{t}"] = dec(100 * max(f(r["frac_ge_099"]) for r in rows), 1)
        N[f"lv_quiet_{t}"] = dec(100 * mean(f(r["quiet_frac"]) for r in rows), 1)
        N[f"lv_quiet_max_{t}"] = dec(100 * max(f(r["quiet_frac"]) for r in rows), 1)
        N[f"lv_pulse_{t}"] = dec(median(f(r["pulse"]) for r in rows), 3)
        N[f"lv_cv_{t}"] = dec(median(f(r["rms_cv"]) for r in rows), 3)
        N[f"lv_peak_{t}"] = dec(median(f(r["peak"]) for r in rows), 2)
    N["lv_pulse_lo_m"] = dec(min(f(r["pulse"]) for r in rr), 3)
    N["lv_pulse_hi_m"] = dec(max(f(r["pulse"]) for r in rr), 3)
    N["lv_pulse_hi_map"] = dec(max(f(r["pulse"]) for r in am), 3)
    # AudioLDM against the other two, in LU (medians)
    N["lv_gap_lo"] = dec(f(N["lv_lufs_m"].replace("$-$", "-")) - f(N["lv_lufs_a"].replace("$-$", "-")), 0)
    N["lv_gap_hi"] = dec(f(N["lv_lufs_a2"].replace("$-$", "-")) - f(N["lv_lufs_a"].replace("$-$", "-")), 0)
    # pulse on the default techno clips, by seed
    for s in SEEDS:
        N[f"pulse_rr_{s}"] = dec(clip[f"ga22d_exp2_steps10_seed{s}"]["pulse"], 2)
        N[f"pulse_ap_m_{s}"] = dec(aprc[f"ga22d_exp2_steps10_seed{s}"]["pulse"], 2)
        N[f"pulse_a2_{s}"] = dec(aprc[f"ga22b_exp2_steps100_seed{s}"]["pulse"], 2)
    N.update(TYPED)

    # ---- sweeps
    # Per-setting means, SDs, and per-seed changes come from the per-clip rows. sweep_summary.csv keeps two
    # decimals and sweep_tests.csv four significant figures, and rounding those again can move the last printed
    # digit (AudioLDM's mean at 50 steps is 3,979.647 Hz, stored as 3979.65).
    factor = {"exp2_step_count": "num_inference_steps", "exp3_guidance_scale": "guidance_scale",
              "exp4_prompt_variation": "prompt_tag", "exp5_duration": "audio_length_in_s"}
    raw = {}
    for r in cm:
        if r["experiment"] in factor:
            v = r[factor[r["experiment"]]]
            raw.setdefault((r["experiment"], r["pipeline"], v if r["experiment"] == "exp4_prompt_variation" else f(v)),
                           []).append(r)
    for r in ss:
        g = raw[(r["experiment"], r["pipeline"], setting_key(r, r["experiment"]))]
        assert sorted(x["seed"] for x in g) == sorted(SEEDS)
        for col, src, tol in (("centroid_mean_hz", "spectral_centroid_hz", 0.0051), ("rms_mean", "waveform_rms", 6e-7),
                              ("generation_time_mean_sec", "generation_time_sec", 6e-4)):
            v = mean(f(x[src]) for x in g)
            assert abs(v - f(r[col])) < tol, (r["experiment"], r["pipeline"], col)
            r[col] = repr(v)
        c = [f(x["spectral_centroid_hz"]) for x in g]
        sd = (sum((y - mean(c)) ** 2 for y in c) / 3) ** 0.5
        assert abs(sd - f(r["centroid_sd_pop_hz"])) < 0.0051
        r["centroid_sd_pop_hz"] = repr(sd)
    for x in stt:
        if x["experiment"] != "exp4_prompt_variation" and x["metric"] == "spectral_centroid_hz":
            ks = sorted(k[2] for k in raw if k[:2] == (x["experiment"], x["pipeline"]))
            by = {k: {r["seed"]: f(r["spectral_centroid_hz"]) for r in raw[(x["experiment"], x["pipeline"], k)]}
                  for k in (ks[0], ks[-1])}
            x["change_first_to_last_setting_by_seed"] = "; ".join(
                f"seed {s}: {repr(by[ks[-1]][s] - by[ks[0]][s])}" for s in SEEDS)
    S = {}
    for r in ss:
        S.setdefault((r["experiment"], r["pipeline"]), []).append(r)
    T = {(r["experiment"], r["pipeline"], r["metric"]): r for r in stt}
    for exp, e in SWEEP.items():
        for p in PIPES:
            t = TAG[p]
            rows = S[(exp, p)]
            if exp == "exp4_prompt_variation":
                rows = sorted(rows, key=lambda r: PROMPT_ORDER.index(r["setting"]))
            for i, r in enumerate(rows):
                N[f"{e}_{t}_m{i}"] = num(r["centroid_mean_hz"], 1)
                N[f"{e}_{t}_r{i}"] = dec(r["rms_mean"], 4)
                N[f"{e}_{t}_t{i}"] = dec(r["generation_time_mean_sec"], 2)
                N[f"{e}_{t}_sd{i}"] = num(r["centroid_sd_pop_hz"], 1)
            for metric, mk in (("spectral_centroid_hz", "c"), ("waveform_rms", "r")):
                x = T[(exp, p, metric)]
                k = f"{e}_{t}_{mk}"
                if mk == "c":
                    N[f"{k}_range"] = num(x["range_of_means"], 1)
                    N[f"{k}_range0"] = num(x["range_of_means"], 0)
                    N[f"{k}_sdw"] = num(x["sd_within_pooled"], 1)
                    N[f"{k}_sdb"] = num(x["sd_between_means"], 1)
                    N[f"{k}_omega"] = num(x["omega_squared"], 2)
                    N[f"{k}_eta"] = dec(x["eta_squared"], 2)
                    N[f"{k}_eta3"] = dec(x["eta_squared"], 3)
                    N[f"{k}_seed"] = dec(x["seed_share_of_variance"], 2)
                    N[f"{k}_seedpct"] = dec(100 * f(x["seed_share_of_variance"]), 0)
                    N[f"{k}_etapct"] = dec(100 * f(x["eta_squared"]), 0)
                    if x["change_first_to_last_setting_by_seed"]:
                        ch = dict(part.split(": ") for part in x["change_first_to_last_setting_by_seed"].split("; "))
                        # one decimal where every change is under 100 Hz, so a change of 0.12 Hz does not print as 0
                        places = 1 if max(abs(f(c)) for c in ch.values()) < 100 else 0
                        for s in SEEDS:
                            N[f"{k}_ch{s}"] = num(ch[f"seed {s}"], places, sign=True)
                for col, nm in (("anova_p", "pa"), ("anova_p_holm", "pah"), ("friedman_p_exact", "pf"),
                                ("friedman_p_exact_holm", "pfh")):
                    N[f"{k}_{nm}"] = pval(x[col])
    # Holm survivors across the 12 centroid tests
    cen = [r for r in stt if r["metric"] == "spectral_centroid_hz"]
    N["n_tests"] = str(len(cen))
    N["n_holm_anova"] = str(sum(f(r["anova_p_holm"]) < 0.05 for r in cen))
    N["n_holm_fried"] = str(sum(f(r["friedman_p_exact_holm"]) < 0.05 for r in cen))
    N["p_floor"] = dec(1 / 14400, 5)
    N["p_floor_n"] = comma(str(14400))
    pf_min = min(f(r["friedman_p_exact"]) for r in stt)
    assert abs(pf_min - 1 / 14400) < 1e-7
    # Seed-blocked ANOVA of the centroid: two-way, setting plus seed, no interaction (error df 8), from the result
    # rows, with Holm over the same 12 tests. The one-way ANOVA in sweep_tests.csv counts seed differences as error.
    from scipy.stats import f as f_dist
    blocked = {}
    for exp in SWEEP:
        for p in PIPES:
            ks = sorted(k[2] for k in raw if k[:2] == (exp, p))
            y = {(k, r["seed"]): f(r["spectral_centroid_hz"]) for k in ks for r in raw[(exp, p, k)]}
            assert len(ks) == 5 and len(y) == 15
            gm = mean(y.values())
            ss_t = sum((v - gm) ** 2 for v in y.values())
            ss_a = 3 * sum((mean(y[(k, s)] for s in SEEDS) - gm) ** 2 for k in ks)
            ss_s = 5 * sum((mean(y[(k, s)] for k in ks) - gm) ** 2 for s in SEEDS)
            blocked[(exp, p)] = f_dist.sf((ss_a / 4) / ((ss_t - ss_a - ss_s) / 8), 4, 8)
    holm_b, run_b = {}, 0.0
    for i, k in enumerate(sorted(blocked, key=blocked.get)):
        run_b = max(run_b, min(1.0, (len(blocked) - i) * blocked[k]))
        holm_b[k] = run_b
    for (exp, p), pb in blocked.items():
        N[f"{SWEEP[exp]}_{TAG[p]}_c_pb"] = pval(pb)
        N[f"{SWEEP[exp]}_{TAG[p]}_c_pbh"] = pval(holm_b[(exp, p)])
    surv = {k for k, v in holm_b.items() if v < 0.05}
    assert surv == {("exp4_prompt_variation", "audioldm2"), ("exp4_prompt_variation", "audioldm"),
                    ("exp3_guidance_scale", "audioldm2"), ("exp3_guidance_scale", "musicldm")}
    N["n_holm_block"] = str(len(surv))
    # the chapter's plain-decimal form of AudioLDM 2's Holm-adjusted blocked p (two significant figures)
    q = Decimal(repr(float(holm_b[("exp3_guidance_scale", "audioldm2")])))
    N["gd_a2_c_pbh_txt"] = str(q.quantize(Decimal(1).scaleb(q.adjusted() - 1), rounding=ROUND_HALF_UP))

    # per-seed values from the result rows
    def cell(exp, p, key, val, s, metric="spectral_centroid_hz"):
        r = [r for r in cm if r["experiment"] == exp and r["pipeline"] == p and r["seed"] == s and r[key] == val]
        assert len(r) == 1, (exp, p, key, val, s)
        return f(r[0][metric])

    gvals = ["1.0", "2.0", "3.5", "5.0", "7.5"]
    # AudioLDM 2 guidance: rises from 1.0 to 5.0 in every seed
    rises = 0
    for s in SEEDS:
        v_ = [cell("exp3_guidance_scale", "audioldm2", "guidance_scale", g, s) for g in gvals[:4]]
        rises += all(b > a for a, b in zip(v_, v_[1:]))
    N["a2_gd_rise_n"] = str(rises)
    N["a2_gd_step12"] = num(f(S[("exp3_guidance_scale", "audioldm2")][1]["centroid_mean_hz"]) -
                            f(S[("exp3_guidance_scale", "audioldm2")][0]["centroid_mean_hz"]), 0, sign=True)
    s456 = [cell("exp3_guidance_scale", "audioldm2", "guidance_scale", g, "456") for g in gvals]
    N["a2_gd_456_50"], N["a2_gd_456_75"] = num(s456[3], 0), num(s456[4], 0)
    N["a2_gd_456_35"] = num(s456[2], 0)
    # AudioLDM 2 and MusicLDM RMS with guidance, MusicLDM RMS with steps: rises in every seed
    for p, exp, key, vals, nm in (("audioldm2", "exp3_guidance_scale", "guidance_scale", gvals, "a2_gd_rms_rise_n"),
                                  ("musicldm", "exp3_guidance_scale", "guidance_scale", gvals, "m_gd_rms_rise_n"),
                                  ("musicldm", "exp2_step_count", "num_inference_steps",
                                   ["10", "25", "50", "100", "200"], "m_st_rms_rise_n")):
        n = 0
        for s in SEEDS:
            v_ = [cell(exp, p, key, g, s, "waveform_rms") for g in vals]
            n += all(b > a for a, b in zip(v_, v_[1:]))
        N[nm] = str(n)
    # MusicLDM guidance: lower at 7.5 than at 1.0 in every seed; seed 42 is not monotonic
    drops = []
    for s in SEEDS:
        drops.append(cell("exp3_guidance_scale", "musicldm", "guidance_scale", "1.0", s) -
                     cell("exp3_guidance_scale", "musicldm", "guidance_scale", "7.5", s))
    assert all(d > 0 for d in drops)
    N["m_gd_drop_n"] = str(sum(d > 0 for d in drops))
    N["m_gd_drop_lo"], N["m_gd_drop_hi"] = num(min(drops), 0), num(max(drops), 0)
    m42 = [cell("exp3_guidance_scale", "musicldm", "guidance_scale", g, "42") for g in gvals]
    N["m_gd42_10"], N["m_gd42_35"], N["m_gd42_75"] = num(m42[0], 0), num(m42[2], 0), num(m42[4], 0)
    assert min(m42) == m42[2] or min(m42) == m42[3]
    # April MusicLDM guidance: lower at 7.5 than at 1.0 in every seed (from the April per-clip table)
    ad = 0
    for s in SEEDS:
        ad += f(aprc[f"ga22d_exp3_guidance1p0_seed{s}"]["centroid_hz"]) > f(aprc[f"ga22d_exp3_guidance7p5_seed{s}"]["centroid_hz"])
    N["ap_gd_drop_n"] = str(ad)
    # April MusicLDM tests (rerun report): eta squared for prompt and guidance; guidance range of means
    sw = rep["sweeps"]
    N["ap_pr_eta"] = dec(sw["exp4_prompt_variation"]["tests_april"]["eta_squared"], 2)
    N["ap_gd_eta"] = dec(sw["exp3_guidance_scale"]["tests_april"]["eta_squared"], 2)
    N["ap_st_pf"] = pval(sw["exp2_step_count"]["tests_april"]["friedman_p_exact"])
    apg = {}
    for s in SEEDS:
        for g, lab in zip(gvals, ["1p0", None, "3p5", "5p0", "7p5"]):
            lbl = f"ga22d_exp2_steps10_seed{s}" if lab is None else f"ga22d_exp3_guidance{lab}_seed{s}"
            apg.setdefault(g, []).append(f(aprc[lbl]["centroid_hz"]))
    apm = [mean(apg[g]) for g in gvals]
    N["ap_gd_range"] = num(max(apm) - min(apm), 0)
    N["ap_gd_m10"], N["ap_gd_m75"] = num(apm[0], 0), num(apm[-1], 0)

    # AudioLDM guidance spread across seeds at 1.0
    N["a_gd_sd10"] = num(S[("exp3_guidance_scale", "audioldm")][0]["centroid_sd_pop_hz"], 0)

    # prompts: AudioLDM 2's order in every seed; AudioLDM's techno and jazz; MusicLDM's "Music"
    def order(p, s):
        v_ = {pt: cell("exp4_prompt_variation", p, "prompt_tag", pt, s) for pt in PROMPT_ORDER}
        return sorted(v_, key=v_.get), v_
    N["a2_pr_order_n"] = str(sum(order("audioldm2", s)[0] == PROMPT_ORDER for s in SEEDS))
    N["a_pr_techno_top_n"] = str(sum(order("audioldm", s)[0][-1] == "techno_baseline" for s in SEEDS))
    N["a_pr_jazz_2nd_n"] = str(sum(order("audioldm", s)[0][-2] == "jazz_piano" for s in SEEDS))
    music_dark, music_quiet = 0, 0
    for s in SEEDS:
        o, v_ = order("musicldm", s)
        music_dark += o[0] == "simple_music"
        rms = {pt: cell("exp4_prompt_variation", "musicldm", "prompt_tag", pt, s, "waveform_rms") for pt in PROMPT_ORDER}
        music_quiet += min(rms, key=rms.get) == "simple_music"
        others = [v_[pt] for pt in PROMPT_ORDER if pt != "simple_music"]
        N[f"m_pr_others_{s}"] = num(max(others) - min(others), 0)
        N[f"m_pr_music_{s}"] = num(v_["simple_music"], 0)
        N[f"m_pr_lo_{s}"] = num(min(v_.values()), 0)
        N[f"m_pr_hi_{s}"] = num(max(v_.values()), 0)
        N[f"m_pr_seedmean_{s}"] = num(mean(v_.values()), 0)
    # AudioLDM: seeds 42 and 456 order the prompts the same way; seed 123 reorders the three darkest
    oa = {s: order("audioldm", s)[0] for s in SEEDS}
    assert oa["42"] == oa["456"] != oa["123"] and oa["123"][3:] == oa["42"][3:]
    N["m_pr_music_dark_n"], N["m_pr_music_quiet_n"] = str(music_dark), str(music_quiet)

    # steps: smallest ANOVA p over the three pipelines; AudioLDM 2's largest gap and its 10-to-200 change
    stp = [f(T[("exp2_step_count", p, "spectral_centroid_hz")]["anova_p"]) for p in PIPES]
    N["st_pa_min"] = dec(min(stp), 2)
    a2s = [f(r["centroid_mean_hz"]) for r in S[("exp2_step_count", "audioldm2")]]
    N["st_a2_change"] = num(a2s[-1] - a2s[0], 1)
    # time against steps (Exp 2) and against length (Exp 5), least squares over the rows
    for p in PIPES:
        t = TAG[p]
        rows = [r for r in cm if r["experiment"] == "exp2_step_count" and r["pipeline"] == p]
        a, b, r2 = fit([f(r["num_inference_steps"]) for r in rows], [f(r["generation_time_sec"]) for r in rows])
        N[f"tst_slope_{t}"] = dec(b, 3)
        N[f"tst_r2_{t}"] = dec(r2, 4)
        rows = [r for r in cm if r["experiment"] == "exp5_duration" and r["pipeline"] == p]
        a, b, r2 = fit([f(r["audio_length_in_s"]) for r in rows], [f(r["generation_time_sec"]) for r in rows])
        N[f"tln_slope_{t}"] = num(b, 3 if p != "musicldm" else 4, sign=True)
    N["tst_ratio"] = dec(f(N["tst_slope_a2"]) / f(N["tst_slope_a"]), 1)
    N["tst_r2_min"] = dec(min(f(N[f"tst_r2_{t}"]) for t in ("a2", "a", "m")), 4)
    # AudioLDM 2's first Exp 5 call and the other 14
    rows = sorted((r for r in cm if r["experiment"] == "exp5_duration" and r["pipeline"] == "audioldm2"),
                  key=lambda r: r["timestamp"])
    N["ln_a2_first"] = dec(rows[0]["generation_time_sec"], 2)
    rest = [f(r["generation_time_sec"]) for r in rows[1:]]
    N["ln_a2_rest_n"] = str(len(rest))
    N["ln_a2_rest_lo"], N["ln_a2_rest_hi"] = dec(min(rest), 2), dec(max(rest), 2)
    assert f(rows[0]["generation_time_sec"]) > max(rest)
    a, b, r2 = fit([f(r["audio_length_in_s"]) for r in rows[1:]], rest)
    N["tln_slope_a2_nofirst"] = num(b, 3, sign=True)
    e1 = [r for r in cm if r["experiment"] == "exp1_baselines" and r["pipeline"] == "audioldm2"][0]
    N["e1_a2_time"] = dec(e1["generation_time_sec"], 2)
    # Exp 5: output length equals the request in every row
    e5 = [r for r in cm if r["experiment"] == "exp5_duration"]
    N["ln_exact_n"] = str(sum(int(r["waveform_samples"]) == round(f(r["audio_length_in_s"]) * int(r["sample_rate"]))
                              and f(r["actual_vs_requested_duration_ratio"]) == 1.0 for r in e5))
    N["ln_rows"] = str(len(e5))
    N["sr"] = comma(str(int(e5[0]["sample_rate"])))
    # guidance and time: range of the means per pipeline
    for p in PIPES:
        tt = [f(r["generation_time_mean_sec"]) for r in S[("exp3_guidance_scale", p)]]
        N[f"gd_t_lo_{TAG[p]}"], N[f"gd_t_hi_{TAG[p]}"] = dec(min(tt), 2), dec(max(tt), 2)

    # ---- seeds (Exp 6)
    pairs = 0
    for p in PIPES:
        for s in SEEDS:
            rs = [r for r in cm if r["experiment"] == "exp6_seed_reproducibility" and r["pipeline"] == p and r["seed"] == s]
            assert len(rs) == 2
            pairs += (rs[0]["waveform_rms"], rs[0]["spectral_centroid_hz"]) == (rs[1]["waveform_rms"], rs[1]["spectral_centroid_hz"])
    N["e6_pairs"] = str(pairs)
    assert all(rep["exp6_pairs_identical"].values())
    for p in PIPES:
        N[f"e6_sd_{TAG[p]}"] = dec(fpc[p]["exp6_centroid_sd_across_seeds_pop_hz"], 1)

    # ---- Exp 7: the loudest-setting rule, and what it picked
    for p in PIPES:
        t = TAG[p]
        st_ = S[("exp2_step_count", p)]
        gd_ = S[("exp3_guidance_scale", p)]
        bs = max(st_, key=lambda r: f(r["rms_mean"]))
        bg = max(gd_, key=lambda r: f(r["rms_mean"]))
        N[f"e7_steps_{t}"] = dec(bs["setting"], 0)
        N[f"e7_gd_{t}"] = dec(bg["setting"], 1)
        e7 = [r for r in cm if r["experiment"] == "exp7_cross_pipeline" and r["pipeline"] == p]
        assert {r["num_inference_steps"] for r in e7} == {N[f"e7_steps_{t}"]}
        assert {f(r["guidance_scale"]) for r in e7} == {f(N[f"e7_gd_{t}"])}
        N[f"e7_cent_{t}"] = num(mean(f(r["spectral_centroid_hz"]) for r in e7), 1)
        N[f"e7_rms_{t}"] = dec(mean(f(r["waveform_rms"]) for r in e7), 4)
        N[f"e7_time_{t}"] = dec(mean(f(r["generation_time_sec"]) for r in e7), 2)
        for r in e7:
            N[f"e7_{t}_{r['prompt_tag'].split('_')[0]}"] = num(r["spectral_centroid_hz"], 0)
    ga_ = {f(r["setting"]): f(r["rms_mean"]) for r in S[("exp3_guidance_scale", "audioldm")]}
    N["e7_a_rms10"], N["e7_a_rms35"] = dec(ga_[1.0], 6), dec(ga_[3.5], 6)
    N["e7_a_margin"] = dec(ga_[1.0] - ga_[3.5], 5)
    sm = {f(r["setting"]): f(r["rms_mean"]) for r in S[("exp2_step_count", "musicldm")]}
    gm = {f(r["setting"]): f(r["rms_mean"]) for r in S[("exp3_guidance_scale", "musicldm")]}
    N["e7_m_rms200"], N["e7_m_rms100"] = dec(sm[200.0], 4), dec(sm[100.0], 4)
    N["e7_m_rms75"], N["e7_m_rms50"] = dec(gm[7.5], 4), dec(gm[5.0], 4)

    # ---- AudioLDM's level at its default setting
    v_ = [cell("exp2_step_count", "audioldm", "num_inference_steps", N["def_steps_a"], s, "waveform_rms") for s in SEEDS]
    e1a = f([r for r in cm if r["experiment"] == "exp1_baselines" and r["pipeline"] == "audioldm"][0]["waveform_rms"])
    for s, x in zip(SEEDS, v_):
        N[f"a_def_rms_{s}"] = dec(x, 4)
    N["a_def_rms_e1"] = dec(e1a, 4)
    N["a_def_ratio"] = dec(max(v_ + [e1a]) / min(v_ + [e1a]), 1)

    # ---- library versions (requirements.txt)
    req = dict(l.split("==", 1) for l in (ROOT / "requirements.txt").read_text().splitlines()
               if "==" in l and not l.startswith("#"))
    N["v_librosa"] = req["librosa"].split()[0]
    N["v_scipy_rr"] = env["versions"]["scipy"]
    return (N,)


def tex_row(cells):
    return " & ".join(cells) + r" \\"


def tables(N):
    T = {}
    # Table I: the pipelines as run
    pcfg = pipeline_configs()["PIPELINE_CONFIGS"]
    ckpt = {p: r"\texttt{" + pcfg[p]["checkpoint"] + "}" for p in PIPES}
    # run dates and GPU: checked in compute() against the result rows and the rerun's env.json
    run = {"audioldm2": "Apr.\\ 10", "audioldm": "Apr.\\ 10", "musicldm": "Nov.\\ 11"}
    gpu = {"audioldm2": "Colab (not logged)", "audioldm": "Colab (not logged)", "musicldm": "A10"}
    lines = [r"\begin{tabular}{@{}l l r r r l@{}}", r"\toprule",
             tex_row(["Pipeline", "Checkpoint", "Steps", "Length, s", "Guidance", "Run (2026); GPU"]), r"\midrule"]
    for p in PIPES:
        t = TAG[p]
        lines.append(tex_row([NAME[p], ckpt[p], N[f"def_steps_{t}"], N[f"def_len_{t}"], N[f"def_gd_{t}"],
                              f"{run[p]}; {gpu[p]}"]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_pipelines.tex"] = "\n".join(lines) + "\n"

    # Table II: level and structure per pipeline, distinct clips
    lines = [r"\begin{tabular}{@{}l r r r r r r@{}}", r"\toprule",
             tex_row(["", "Clips", "LUFS", "dBFS", r"$\geq$0.99, \%", "Pulse", "CV"]), r"\midrule"]
    for t, lab in (("a2", "AudioLDM 2 (Apr.)"), ("a", "AudioLDM (Apr.)"), ("map", "MusicLDM (Apr.)"),
                   ("m", "MusicLDM (Nov.)")):
        lines.append(tex_row([lab, N[f"lv_n_{t}"], N[f"lv_lufs_{t}"], N[f"lv_dbfs_{t}"], N[f"lv_clip_{t}"],
                              N[f"lv_pulse_{t}"], N[f"lv_cv_{t}"]]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_level.tex"] = "\n".join(lines) + "\n"

    # Table III: centroid means per setting, and the tests
    head = {"st": ("Steps", ["10", "25", "50", "100", "200"]),
            "gd": ("Guidance", ["1.0", "2.0", "3.5", "5.0", "7.5"]),
            "pr": ("Prompt", [PROMPT_LABEL[p] for p in PROMPT_ORDER]),
            "ln": ("Length, s", ["2.5", "5", "10", "15", "20"])}
    lines = [r"\begin{tabular}{@{}l l r r r r r r r r r r r@{}}", r"\toprule",
             tex_row(["Sweep", "Pipeline", r"\multicolumn{5}{c}{Mean centroid at each setting, Hz}", "Range",
                      r"$\omega^2$", "Seed", "One-way $p$ (Holm)", "Blocked $p$ (Holm)", "Friedman $p$ (Holm)"]),
             r"\cmidrule(lr){3-7}"]
    for e in ("st", "gd", "pr", "ln"):
        name, vals = head[e]
        lines.append(r"\midrule")
        lines.append(tex_row(["", ""] + [r"\emph{" + v + "}" for v in vals] + ["", "", "", "", "", ""]))
        for i, p in enumerate(PIPES):
            t = TAG[p]
            k = f"{e}_{t}_c"
            lines.append(tex_row([name if i == 0 else "", NAME[p]] + [N[f"{e}_{t}_m{j}"] for j in range(5)] +
                                 [N[f"{k}_range"], N[f"{k}_omega"], N[f"{k}_seed"],
                                  f"{N[k + '_pa']} ({N[k + '_pah']})", f"{N[k + '_pb']} ({N[k + '_pbh']})",
                                  f"{N[k + '_pf']} ({N[k + '_pfh']})"]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_sweeps.tex"] = "\n".join(lines) + "\n"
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
