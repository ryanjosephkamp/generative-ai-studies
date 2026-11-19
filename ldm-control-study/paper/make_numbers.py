# make_numbers.py
# Writes the numbers and tables used by main.tex from the committed result files, so that the
# numbers in the paper are not typed by hand. Exceptions are listed in the paper's
# "Reproducing the results" section: the values in TYPED below, and the settings in SETUP,
# which come from the code.
#
# Inputs (relative to the project folder):
#   hw12_experiments/exp*/exp*.csv                    the March runs' logs (seven CSVs)
#   hw12_printouts/group_*_execution_log.txt          the March runs' printouts
#   hw12_experiments/exp4_ga17c_compel_rerun/         the GA17C rerun: exp4_rerun.csv, preflight.json,
#                                                     DONE.json, env.json, analysis/per_image.csv,
#                                                     analysis/report.json
#
# Outputs (in paper/): numbers.tex, table_methods.tex, table_sweeps.tex, table_img2img.tex,
# table_compel.tex, table_seed.tex
#
# Usage (from the project folder or from paper/):
#     python paper/make_numbers.py

import csv
import json
import re
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
EXP = ROOT / "hw12_experiments"
LOGS = ROOT / "hw12_printouts"
RERUN = EXP / "exp4_ga17c_compel_rerun"
GROUPS = "abcde"
SCRIPT = {"a": "GA17A", "b": "GA17B", "c": "GA17C", "d": "GA17D", "e": "GA17E"}
SWEEP_CSV = {"a": ("exp2_ga17a_strength", "generation_time_sec"),
             "b": ("exp3_ga17b_inpainting", "generation_time_sec"),
             "c": ("exp4_ga17c_compel", "generation_time_sec"),
             "d": ("exp5_ga17d_sega", "generation_time_sec"),
             "e": ("exp6_ga17e_ledits", "total_time_sec")}

# Typed. Measured on the saved March images, which are not in this repository (363 PNG files,
# 256 MB). Mean |difference| is on the 0 to 255 scale at each image's own size; SSIM on
# grayscale at 256 x 256.
TYPED = {
    # image counts from the saved files
    "n_saved": 363, "n_distinct": 325, "n_lost": 8, "n_png_folders": 392, "n_figure_png": 29,
    "mask_pct": "13.2",
    # seed test (Exp 7), 10 images per method; population variance (divide by n)
    "seed": {  # rms SD, mean per-pixel SD, MAD, CV, rms SD with n - 1
        "e": ("4.77", "3.63", "2.97", "0.0702", "5.03"),
        "a": ("15.91", "12.96", "10.55", "0.1873", "16.78"),
        "b": ("24.23", "9.56", "8.03", "0.0810", "25.54"),
        "c": ("53.39", "52.42", "44.91", "0.4359", "56.27"),
        "d": ("60.26", "59.35", "50.68", "0.5560", "63.51"),
    },
    "inp_sd_in": "62.3", "inp_sd_out": "1.53", "inp_var_in_pct": "96.6", "inp_far_diff": "7.0",
    "ledits_pair_lo": "4.36", "ledits_pair_hi": "4.55",
    # img2img 2A, mean of seeds 42, 123, 456, against the input photo and the same seed's 1.0 output
    "i2i_strength": ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0"],
    "i2i_diff": ["4.33", "6.21", "8.12", "10.52", "14.06", "18.55", "23.91", "30.06", "42.56", "51.38"],
    "i2i_ssim": ["0.944", "0.899", "0.852", "0.787", "0.697", "0.584", "0.467", "0.386", "0.326", "0.295"],
    "i2i_to1": ["50.93", "50.77", "50.52", "50.02", "49.11", "47.65", "44.26", "36.54", "16.76", "0.00"],
    "i2i_dog_vs_toy_09": "74.0", "i2i_photos": "85.2",
    # inpainting 3A, mean of three seeds, change inside the mask at strength 0.5 and 1.0
    "inp_in_05": "40.0", "inp_in_10": "78.6",
    # Compel 4A emphasis against the plain prompt, --- to +++++ (eight levels)
    "c4a_s42_lo": "8.02", "c4a_s42_hi": "19.24", "c4a_s123_lo": "5.34", "c4a_s123_hi": "15.65",
    "c_between_seeds": "62.10",
    # SEGA, seed 96 against its unedited face; 5A against the gs 1 image, mean of three seeds
    "sega_t075": "12.41", "sega_t099": "6.04", "sega_t075_pct": "12.4", "sega_t099_pct": "3.8",
    "sega_g2": "3.05", "sega_g20": "16.12",
    "sega_w0": "7.39", "sega_w8_lo": "6.46", "sega_w12": "5.42", "sega_w20": "3.06",
    "sega_young": "2.21",
    # LEDITS++ against the input photo
    "le_recon_psnr_lo": "28.76", "le_recon_psnr_hi": "29.08",
    "le_skip_lo": "5.59", "le_skip_hi": "5.98", "le_exp7_lo": "5.71", "le_exp7_hi": "5.91",
    "le_inv": ["7.49", "6.58", "6.10", "5.76", "5.49", "5.39"],
}

# Settings, from kamp_hw12.py and the pipelines' defaults in diffusers 0.37.
SETUP = [
    # label, method, checkpoint, size, steps and guidance, default settings, input
    ("A", "Img2img", "SDXL Refiner 1.0", "1024", r"50-step schedule; guidance 5.0",
     "strength 0.5", "toy-astronaut photo"),
    ("B", "Inpainting", "SDXL Base 1.0", "512", r"50 steps; guidance 7.5",
     "strength 0.8", "dog-on-bench photo, mask"),
    ("C", "Compel", "SDXL Base 1.0", "1024", r"30 steps; guidance 5.0",
     r"``a humanoid robot eating pasta''", "none"),
    ("D", "SEGA", "SD 1.4", "512", r"50 steps; guidance 7.5",
     r"prompt ``a photo of the face of a man''; edit ``smiling, smile'', edit guidance 4, warmup 10, "
     r"threshold 0.99, momentum 0.3 (beta 0.6)", "none"),
    ("E", "LEDITS++", "SD 1.5", "512", r"invert 50, edit 50",
     r"remove ``glasses'', skip 0.2, edit guidance 1.5, threshold 0.95", "man-in-glasses photo"),
]

SWEEPS = [
    # sub-experiment prefix (csv), csv key, label, values
    ("2a", "a", "Img2img strength", r"0.1 to 1.0, step 0.1"),
    ("2b", "a", "Img2img prompt", r"3 prompts $\times$ strength 0.3, 0.5, 0.7"),
    ("2c", "a", "Img2img, dog photo", r"strength 0.3, 0.5, 0.7, 0.9"),
    ("3a", "b", "Inpainting strength", r"0.5 to 1.0, step 0.1"),
    ("3b", "b", "Inpainting steps", r"20, 35, 50, 75, 100"),
    ("3c", "b", "Inpainting prompt", r"3 prompts"),
    ("3d", "b", "Strength and steps", r"5 pairs, about 40 steps run"),
    ("3e", "b", "Subjects", r"5 prompts, the tiger among them (2 images kept)"),
    ("4a", "c", "Compel emphasis", r"\texttt{-{}-{}-} to \texttt{+++++}"),
    ("4b", "c", "Compel weights", r"style weight 0.0 to 0.8"),
    ("4c", "c", "Compel styles", r"3 styles $\times$ 3 weights"),
    ("5a", "d", "SEGA edit guidance", r"1, 2, 4, 6, 8, 12, 16, 20"),
    ("5b", "d", "SEGA threshold", r"0.75, 0.85, 0.90, 0.95, 0.99"),
    ("5c", "d", "SEGA warmup", r"0, 1, 3, 5, 8, 12, 20"),
    ("5d", "d", "SEGA removal, no glasses", r"edit guidance 2 to 12"),
    ("5e", "d", "SEGA two edits", r"7 guidance pairs"),
    ("5f", "d", "SEGA other concepts", r"3 concepts"),
    ("6a", "e", "LEDITS++ skip", r"0.0 to 0.6, step 0.1"),
    ("6b", "e", "LEDITS++ inversion steps", r"10, 20, 30, 50, 75, 100"),
    ("6c", "e", "LEDITS++ edit guidance", r"0.5, 1, 1.5, 2, 3, 5, 8"),
    ("6d", "e", "LEDITS++ threshold", r"0.75, 0.85, 0.90, 0.95, 0.99"),
    ("6e", "e", "LEDITS++ no edit", r"skip 0.0 to 0.5"),
]
SWEEP_SEEDS = {"2a": "3", "2b": "2", "2c": "2", "3a": "3", "3b": "2", "3c": "2", "3d": "2", "3e": "2",
               "4a": "3", "4b": "2", "4c": "2", "5a": "3", "5b": "2", "5c": "2", "5d": "2", "5e": "2",
               "5f": "1", "6a": "3*", "6b": "2*", "6c": "2*", "6d": "2*", "6e": "1*"}

METHOD = {"a": "Img2img", "b": "Inpainting", "c": "Compel", "d": "SEGA", "e": "LEDITS++"}
STYLE_KEY = {"a van gogh painting": "clip_vangogh", "a pencil sketch": "clip_pencil",
             "a watercolor painting": "clip_watercolor"}
WEIGHTS = ["0.0", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8"]


def dec(x, places):
    q = Decimal(1).scaleb(-places)
    return str(Decimal(repr(round(float(x), 10))).quantize(q, rounding=ROUND_HALF_UP))


def decs(s, places):
    """Round a number given as a string (as stored in a CSV) half up."""
    q = Decimal(1).scaleb(-places)
    return str(Decimal(str(s)).quantize(q, rounding=ROUND_HALF_UP))


def mean(v):
    return sum(v) / len(v)


def sd(v):
    m = mean(v)
    return (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5


def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = ranks(x), ranks(y)
    mx, my = mean(rx), mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den


def fit(x, y):
    mx, my = mean(x), mean(y)
    sxx = sum((a - mx) ** 2 for a in x)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    b = sxy / sxx
    a = my - b * mx
    ss_res = sum((yy - (a + b * xx)) ** 2 for xx, yy in zip(x, y))
    ss_tot = sum((yy - my) ** 2 for yy in y)
    return a, b, 1 - ss_res / ss_tot


def comma(n):
    return f"{n:,}"


def sessions():
    """Start and end of each group's full run, from the printouts."""
    out = {}
    for g in GROUPS:
        t = (LOGS / f"group_{g}_execution_log.txt").read_text()
        s = datetime.fromisoformat(re.search(r"\[SESSION START\] (\S+)", t).group(1))
        e = datetime.fromisoformat(re.search(r"\[SESSION END\] (\S+)", t).group(1))
        out[g] = (s, e, t.count("[IMG]"))
    return out


def rows_any(path):
    """Rows of a CSV whose rows have different layouts (exp1, exp7): script, seed, time, timestamp."""
    rows = list(csv.reader(open(path)))[1:]
    return [{"script": r[2], "seed": r[3], "time": float(r[-2]), "ts": datetime.fromisoformat(r[-1]),
             "raw": r} for r in rows]


def compute():
    N = {}
    S = sessions()
    gscript = {SCRIPT[g]: g for g in GROUPS}

    # ---- counts
    N["n_calls"] = str(sum(S[g][2] for g in GROUPS))
    for g in GROUPS:
        N[f"n_calls_{g}"] = str(S[g][2])
    csvs = sorted(p for p in EXP.glob("exp*/exp*.csv") if "rerun" not in p.parent.name)
    n_rows = {p.parent.name: sum(1 for _ in csv.reader(open(p))) - 1 for p in csvs}
    N["n_csv_rows"] = str(sum(n_rows.values()))
    N["n_csvs"] = str(len(csvs))
    e1 = rows_any(EXP / "exp1_baselines/exp1_baselines.csv")
    e7 = rows_any(EXP / "exp7_seed_sensitivity/exp7_seed_sensitivity.csv")
    dry1 = [r for r in e1 if r["ts"] < S[gscript[r["script"]]][0]]
    dry7 = [r for r in e7 if r["ts"] < S[gscript[r["script"]]][0]]
    N["n_dry"] = str(len(dry1) + len(dry7))
    N["n_dry_exp1"] = str(len(dry1))
    N["n_dry_exp7"] = str(len(dry7))
    sweep_rows = {g: list(csv.DictReader(open(EXP / f"{SWEEP_CSV[g][0]}/{SWEEP_CSV[g][0]}.csv"))) for g in GROUPS}
    N["n_sweep"] = str(sum(len(v) for v in sweep_rows.values()))
    full1 = [r for r in e1 if r not in dry1]
    full7 = [r for r in e7 if r not in dry7]
    N["n_exp1"] = str(len(full1))
    N["n_exp7"] = str(len(full7))
    N["n_saved"] = str(TYPED["n_saved"])
    N["n_distinct"] = str(TYPED["n_distinct"])
    N["n_lost"] = str(TYPED["n_lost"])
    N["n_png_folders"] = str(TYPED["n_png_folders"])
    N["n_figure_png"] = str(TYPED["n_figure_png"])
    N["mask_pct"] = TYPED["mask_pct"]
    sub_counts = {}
    for g in GROUPS:
        for r in sweep_rows[g]:
            k = r["sub_experiment"][:2]
            sub_counts[k] = sub_counts.get(k, 0) + 1
    # Compel images made from a literal bracketed prompt: 4B and 4C, plus Exp 1's third Compel image
    lit = [r for r in sweep_rows["c"] if r["prompt_raw"].startswith("[")]
    lit1 = [r for r in full1 if r["raw"][4].startswith("[")]
    N["n_literal"] = str(len(lit) + len(lit1))
    N["n_compel_calls"] = N["n_calls_c"]

    # ---- sessions
    dur = {g: (S[g][1] - S[g][0]).total_seconds() for g in GROUPS}
    N["sess_lo"] = dec(min(dur.values()), 0)
    N["sess_hi"] = dec(max(dur.values()), 0)

    # ---- timing over the sweeps
    tot = 0.0
    for g in GROUPS:
        v = [float(r[SWEEP_CSV[g][1]]) for r in sweep_rows[g]]
        N[f"sweep_mean_{g}"] = dec(mean(v), 3)
        N[f"sweep_n_{g}"] = str(len(v))
        tot += sum(v)
    N["sweep_total"] = dec(tot, 1)
    # default settings: the full-run Exp 7 rows (ten per method)
    dft = {}
    for g in GROUPS:
        v = [r["time"] for r in full7 if r["script"] == SCRIPT[g]]
        assert len(v) == 10, (g, len(v))
        dft[g] = mean(v)
        N[f"dft_{g}"] = dec(mean(v), 3)
        N[f"dft2_{g}"] = dec(mean(v), 2)
        N[f"dft_sd_{g}"] = dec(sd(v), 3)
    e7e = [r for r in full7 if r["script"] == "GA17E"]
    N["le_inv_time"] = dec(mean([float(r["raw"][-4]) for r in e7e]), 2)
    N["le_edit_time"] = dec(mean([float(r["raw"][-3]) for r in e7e]), 2)
    first = {}
    for g in GROUPS:
        rs = sorted((r for r in full1 if r["script"] == SCRIPT[g]), key=lambda r: r["ts"])
        first[g] = rs[0]["time"]
        N[f"first_{g}"] = dec(rs[0]["time"], 3)
    N["first_lo"] = dec(min(first.values()), 1)
    N["first_hi"] = dec(max(first.values()), 1)
    # img2img fit on 2A: time against int(50 x strength)
    a2 = [r for r in sweep_rows["a"] if r["sub_experiment"] == "2a"]
    x = [int(50 * float(r["strength"])) for r in a2]
    y = [float(r["generation_time_sec"]) for r in a2]
    a, b, r2 = fit(x, y)
    N["i2i_icpt"] = dec(a, 3)
    N["i2i_slope"] = dec(b, 4)
    N["i2i_slope2"] = dec(b, 3)
    N["i2i_r2"] = dec(r2, 3)
    by_s = {}
    for r in a2:
        by_s.setdefault(r["strength"], []).append(float(r["generation_time_sec"]))
    N["i2i_t01"] = dec(mean(by_s["0.1"]), 2)
    N["i2i_t10"] = dec(mean(by_s["1.0"]), 2)
    c2 = [r for r in sweep_rows["a"] if r["sub_experiment"] == "2c"]
    res = [a + b * int(50 * float(r["strength"])) - float(r["generation_time_sec"]) for r in c2]
    N["i2i_dog_faster_lo"] = dec(min(res), 2)
    N["i2i_dog_faster_hi"] = dec(max(res), 2)
    # inpainting: time against steps run, int(steps x strength), over all Exp 3 rows
    x = [int(int(r["num_inference_steps"]) * float(r["strength"])) for r in sweep_rows["b"]]
    y = [float(r["generation_time_sec"]) for r in sweep_rows["b"]]
    a, b, r2 = fit(x, y)
    N["inp_icpt"] = dec(a, 3)
    N["inp_slope"] = dec(b, 4)
    N["inp_r2"] = dec(r2, 3)
    # time per image divided by steps, at the defaults
    N["per_step_c"] = dec(dft["c"] / 30, 3)
    N["per_step_d"] = dec(dft["d"] / 50, 3)
    N["per_step_e"] = dec(dft["e"] / 100, 3)
    # LEDITS++ total time by inversion steps (6B)
    b6 = {}
    for r in sweep_rows["e"]:
        if r["sub_experiment"].startswith("6b"):
            b6.setdefault(int(r["num_inversion_steps"]), []).append(float(r["total_time_sec"]))
    N["le_t10"] = dec(mean(b6[10]), 2)
    N["le_t100"] = dec(mean(b6[100]), 2)
    # run counts per LEDITS++ setting
    cnt = {}
    for r in sweep_rows["e"]:
        cnt[r["sub_experiment"]] = cnt.get(r["sub_experiment"], 0) + 1
    N["le_n_skip"] = str(sum(v for k, v in cnt.items() if k.startswith("6a")))
    N["le_n_inv"] = str(sum(v for k, v in cnt.items() if k.startswith("6b")))
    N["le_n_g05"] = str(cnt["6c_egs0.5"])
    N["le_n_g10"] = str(cnt["6c_egs1.0"])
    N["le_n_g15up"] = str(sum(v for k, v in cnt.items() if k.startswith("6c") and float(k[6:]) >= 1.5))
    N["le_n_t095"] = str(sum(v for k, v in cnt.items() if k.startswith("6d") and float(k[4:]) <= 0.95))
    N["le_n_t099"] = str(cnt["6d_t0.99"])

    # ---- seed test (typed)
    sd_ = TYPED["seed"]
    for g in GROUPS:
        rms, msd, mad, cv, rms1 = sd_[g]
        N[f"seed_rms_{g}"], N[f"seed_msd_{g}"], N[f"seed_mad_{g}"], N[f"seed_cv_{g}"], N[f"seed_rms1_{g}"] = rms, msd, mad, cv, rms1
    rms = {g: float(sd_[g][0]) for g in GROUPS}
    mad = {g: float(sd_[g][2]) for g in GROUPS}
    N["ratio_d_e"] = dec(rms["d"] / rms["e"], 1)
    N["ratio_c_b"] = dec(rms["c"] / rms["b"], 1)
    N["ratio_mad_lo"] = dec(min(mad[t] for t in "cd") / max(mad[i] for i in "eab"), 1)
    N["ratio_mad_hi"] = dec(max(mad[t] for t in "cd") / min(mad[i] for i in "eab"), 1)
    N["rms_n1_pct"] = dec(((10 / 9) ** 0.5 - 1) * 100, 1)  # dividing by n - 1 = 9 instead of n = 10
    for k in ("inp_sd_in", "inp_sd_out", "inp_var_in_pct", "inp_far_diff", "ledits_pair_lo", "ledits_pair_hi"):
        N[k] = TYPED[k]

    # ---- img2img (typed)
    for k in ("i2i_dog_vs_toy_09", "i2i_photos"):
        N[k] = TYPED[k]
    d = dict(zip(TYPED["i2i_strength"], TYPED["i2i_diff"]))
    s = dict(zip(TYPED["i2i_strength"], TYPED["i2i_ssim"]))
    t = dict(zip(TYPED["i2i_strength"], TYPED["i2i_to1"]))
    N["i2i_d01"], N["i2i_d10"] = decs(d["0.1"], 1), decs(d["1.0"], 1)
    N["i2i_s01"], N["i2i_s04"], N["i2i_s07"] = s["0.1"], s["0.4"], s["0.7"]
    N["i2i_to1_07"], N["i2i_to1_09"] = decs(t["0.7"], 1), decs(t["0.9"], 1)

    # ---- inpainting, Compel 4A, SEGA, LEDITS++ (typed)
    for k in ("inp_in_05", "inp_in_10", "c4a_s42_lo", "c4a_s42_hi", "c4a_s123_lo", "c4a_s123_hi",
              "c_between_seeds", "sega_t075", "sega_t099", "sega_t075_pct", "sega_t099_pct", "sega_g2",
              "sega_g20", "sega_w0", "sega_w8_lo", "sega_w12", "sega_w20", "sega_young",
              "le_recon_psnr_lo", "le_recon_psnr_hi", "le_skip_lo", "le_skip_hi", "le_exp7_lo", "le_exp7_hi"):
        N[k] = TYPED[k]
    N["le_skip_range"] = dec(float(TYPED["le_skip_hi"]) - float(TYPED["le_skip_lo"]), 2)
    N["le_exp7_range"] = dec(float(TYPED["le_exp7_hi"]) - float(TYPED["le_exp7_lo"]), 2)
    N["le_inv10"], N["le_inv100"] = TYPED["le_inv"][0], TYPED["le_inv"][-1]

    # ---- Compel emphasis weights (Compel: 1.1 per "+", 0.9 per "-")
    N["emph_lo"] = dec(0.9 ** 3, 2)
    N["emph_hi"] = dec(1.1 ** 5, 2)
    pre = json.load(open(RERUN / "preflight.json"))
    em = [e for e in pre["informational"]["emphasis_4a_vs_plain"] if e["cond"]["rel_l2"] > 0]  # the 8 levels, not the plain prompt
    N["emph_levels"] = str(len(em))
    N["emph_cond_lo"] = dec(min(e["cond"]["rel_l2"] for e in em), 3)
    N["emph_cond_hi"] = dec(max(e["cond"]["rel_l2"] for e in em), 3)
    N["emph_pool_lo"] = dec(min(e["pooled"]["rel_l2"] for e in em), 3)
    N["emph_pool_hi"] = dec(max(e["pooled"]["rel_l2"] for e in em), 3)

    # ---- conditioning checks (preflight.json, SDXL's own encoders)
    ch = pre["checks"]
    N["n_bracket_strings"] = str(ch["logged_bracket_strings_are_one_literal_prompt"]["count"])
    N["n_parse_units"] = str(ch["operators_parse_to_unit_weights"]["units"])
    bl = ch["blend_moves_away_from_plain_as_style_weight_grows"]
    N["blend_cond_01"] = dec(bl["cond_rel_l2"][1], 4)
    N["blend_cond_08"] = dec(bl["cond_rel_l2"][8], 4)
    N["blend_pool_01"] = dec(bl["pooled_rel_l2"][1], 3)
    N["blend_pool_08"] = dec(bl["pooled_rel_l2"][8], 3)
    ws = ch["blend_is_weighted_sum_of_its_prompts"]
    N["blend_sum_cond"] = dec(ws["cond_rel_l2"], 5)
    N["blend_sum_pool"] = dec(ws["pooled_rel_l2"], 5)
    an = ch["and_moves_away_from_1_0_as_style_weight_grows"]
    N["and_cond_01"] = dec(an["cond_rel_l2"][1], 4)
    N["and_cond_08"] = dec(an["cond_rel_l2"][8], 4)
    N["and_pool_lo"] = dec(min(an["pooled_rel_l2_vs_1_0"][1:]), 3)
    N["and_pool_hi"] = dec(max(an["pooled_rel_l2_vs_1_0"][1:]), 3)
    lb = [e["cond"]["rel_l2"] for e in pre["informational"]["logged_bracket_vs_its_1_0_string"][1:]]
    N["brk_cond_lo"] = dec(min(lb), 3)
    N["brk_cond_hi"] = dec(max(lb), 3)
    b10 = pre["informational"]["logged_bracket_1_0_vs_plain"]
    N["brk10_cond"] = dec(b10["cond"]["rel_l2"], 3)
    N["brk10_pool"] = dec(b10["pooled"]["rel_l2"], 3)

    # ---- the rerun's images (per_image.csv; report.json)
    pi = list(csv.DictReader(open(RERUN / "analysis/per_image.csv")))

    def series(source, arm, sub, style, seed):
        rs = [r for r in pi if r["source"] == source and r["arm"] == arm and r["sub_experiment"].startswith(sub)
              and r["style_prompt"] == style and r["seed"] == seed]
        return sorted(rs, key=lambda r: float(r["weight_style"]))

    van = "a van gogh painting"
    for arm, src in (("blend", "rerun"), ("and", "rerun"), ("bracket", "logged")):
        for seed in ("42", "123"):
            rs = series(src, arm, "4b", van, seed)
            assert [decs(r["weight_style"], 1) for r in rs] == WEIGHTS, (arm, seed)
            w = [float(r["weight_style"]) for r in rs]
            dp = [float(r["mad_vs_plain"]) for r in rs]
            cv = [float(r["clip_vangogh"]) for r in rs]
            cc = [float(r["clip_content"]) for r in rs]
            for i, r in enumerate(rs):
                tag = WEIGHTS[i].replace(".", "")
                N[f"{arm}_d_{seed}_{tag}"] = dec(dp[i], 2)
                N[f"{arm}_v_{seed}_{tag}"] = decs(r["clip_vangogh"], 3)
                N[f"{arm}_c_{seed}_{tag}"] = decs(r["clip_content"], 3)
                N[f"{arm}_r_{seed}_{tag}"] = dec(float(r["mad_vs_ref"]), 2)
            N[f"{arm}_rho_d_{seed}"] = dec(spearman(w, dp), 2)
            N[f"{arm}_rho_v_{seed}"] = dec(spearman(w, cv), 2)
            N[f"{arm}_vspread_{seed}"] = dec(max(cv) - min(cv), 3)
            N[f"{arm}_vlo_{seed}"] = dec(min(cv), 3)
            N[f"{arm}_vhi_{seed}"] = dec(max(cv), 3)
            nz = [float(r["mad_vs_ref"]) for r in rs[1:]]
            N[f"{arm}_rlo_{seed}"] = dec(min(nz), 2)
            N[f"{arm}_rhi_{seed}"] = dec(max(nz), 2)
            N[f"{arm}_dlo_{seed}"] = dec(min(dp), 2)
            N[f"{arm}_dhi_{seed}"] = dec(max(dp), 2)
            N[f"{arm}_clo_{seed}"] = dec(min(cc), 3)
            N[f"{arm}_chi_{seed}"] = dec(max(cc), 3)
    # 4C pencil: the March literal strings against the blend's (0.2, 0.8) images, by CLIP's pencil similarity
    bp = [float(r["clip_pencil"]) for r in pi if r["arm"] == "bracket" and r["sub_experiment"].startswith("4c_bracket_pencil")]
    N["brk_pencil_lo"], N["brk_pencil_hi"] = dec(min(bp), 3), dec(max(bp), 3)
    for seed in ("42", "123"):
        r = [r for r in pi if r["sub_experiment"] == "4c_blend_pencil_0.2" and r["seed"] == seed]
        assert len(r) == 1 and r[0]["weight_style"].startswith("0.8"), seed
        N[f"blend_pencil_08_{seed}"] = decs(r[0]["clip_pencil"], 3)
    # blend: content similarity up to style weight 0.3, and from 0.6
    bl_rows = [r for s in ("42", "123") for r in series("rerun", "blend", "4b", van, s)]
    lo = [float(r["clip_content"]) for r in bl_rows if float(r["weight_style"]) <= 0.3 + 1e-9]
    hi = [float(r["clip_content"]) for r in bl_rows if float(r["weight_style"]) >= 0.6 - 1e-9]
    N["blend_c_upto03_lo"], N["blend_c_upto03_hi"] = dec(min(lo), 3), dec(max(lo), 3)
    N["blend_c_from06_lo"], N["blend_c_from06_hi"] = dec(min(hi), 3), dec(max(hi), 3)
    # March bracketed 4B: change from the plain image across all 18 images; CLIP van Gogh by seed
    br = [r for s in ("42", "123") for r in series("logged", "bracket", "4b", van, s)]
    N["brk_plain_lo"] = dec(min(float(r["mad_vs_plain"]) for r in br), 2)
    N["brk_plain_hi"] = dec(max(float(r["mad_vs_plain"]) for r in br), 2)
    N["brk_n"] = str(len(br))
    # March bracketed 4C: within a style and seed, change between weights; from the plain image
    br4c = [r for r in pi if r["source"] == "logged" and r["sub_experiment"].startswith("4c")]
    nz = [float(r["mad_vs_ref"]) for r in br4c if r["mad_vs_ref"] and float(r["mad_vs_ref"]) > 0]
    N["brk4c_ref_lo"], N["brk4c_ref_hi"] = dec(min(nz), 2), dec(max(nz), 2)
    N["brk4c_plain_lo"] = dec(min(float(r["mad_vs_plain"]) for r in br4c), 2)
    N["brk4c_plain_hi"] = dec(max(float(r["mad_vs_plain"]) for r in br4c), 2)
    # the March plain-prompt images (4A baseline), CLIP similarity to the style prompt
    for r in pi:
        if r["source"] == "logged" and r["arm"] == "logged_plain" and r["seed"] in ("42", "123"):
            N[f"march_plain_v_{r['seed']}"] = decs(r["clip_vangogh"], 3)
            N[f"march_plain_c_{r['seed']}"] = decs(r["clip_content"], 3)
    # 4C blend series: own-style similarity rising at 0.2, 0.5, 0.8
    rise = 0
    nser = 0
    for style in STYLE_KEY:
        for seed in ("42", "123"):
            rs = sorted((r for r in pi if r["source"] == "rerun" and r["arm"] == "blend"
                         and r["sub_experiment"].startswith("4c") and r["style_prompt"] == style and r["seed"] == seed),
                        key=lambda r: float(r["weight_style"]))
            v = [float(r[STYLE_KEY[style]]) for r in rs]
            nser += 1
            rise += all(b > a for a, b in zip(v, v[1:]))
    N["c4c_rise"], N["c4c_series"] = str(rise), str(nser)
    # own-style and content similarity by style weight, both arms, 4B and 4C
    for arm in ("blend", "and"):
        for wt in ("0.2", "0.5", "0.8"):
            rs = [r for r in pi if r["source"] == "rerun" and r["arm"] == arm and decs(r["weight_style"] or "0", 1) == wt
                  and r["style_prompt"] in STYLE_KEY]
            own = [float(r[STYLE_KEY[r["style_prompt"]]]) for r in rs]
            con = [float(r["clip_content"]) for r in rs]
            tag = wt.replace(".", "")
            N[f"{arm}_own_{tag}_lo"], N[f"{arm}_own_{tag}_hi"] = dec(min(own), 3), dec(max(own), 3)
            N[f"{arm}_con_{tag}_lo"], N[f"{arm}_con_{tag}_hi"] = dec(min(con), 3), dec(max(con), 3)
    rep = json.load(open(RERUN / "analysis/report.json"))
    chk = rep["checks"]
    N["chk_lo"] = dec(min(c["mad"] for c in chk), 2)
    N["chk_hi"] = dec(max(c["mad"] for c in chk), 2)
    N["chk_ssim_lo"] = dec(min(c["ssim"] for c in chk), 3)
    N["chk_ssim_hi"] = dec(max(c["ssim"] for c in chk), 3)
    N["chk_n"] = str(len(chk))
    N["chk_identical"] = str(sum(bool(c["pixels_identical"]) for c in chk))
    det = rep["determinism"]
    N["det_n"] = str(len(det))
    N["det_identical"] = str(sum(bool(x["pixels_identical"]) for x in det))
    done = json.load(open(RERUN / "DONE.json"))
    N["rr_units"] = str(done["units_done"])
    N["rr_distinct"] = str(done["distinct_images"])
    N["rr_wall"] = dec(done["wall_seconds_this_start"], 1)
    rr = list(csv.DictReader(open(RERUN / "exp4_rerun.csv")))
    N["rr_rows"] = str(len(rr))
    N["rr_blend"] = str(sum(r["arm"] == "blend" for r in rr))
    N["rr_and"] = str(sum(r["arm"] == "and" for r in rr))
    N["rr_check"] = str(sum(r["arm"] == "check" for r in rr))
    tt = [float(r["generation_time_sec"]) for r in rr]
    N["rr_per_image"] = dec(mean(tt), 3)
    N["rr_per_image_sd"] = dec(sd(tt), 3)
    N["rr_gen_total"] = dec(sum(tt), 1)
    N["rr_n_images_repo"] = str(len(list((RERUN / "images").glob("*.png"))))
    N["and_tokens"] = str(pre["informational"]["and_series"][1]["tokens"])
    # library versions: requirements.txt (torch, diffusers, and transformers as logged in March) and the rerun's env.json
    req = dict(re.findall(r"(?m)^([A-Za-z_]+)==(\S+)", (ROOT / "requirements.txt").read_text()))
    for k in ("torch", "diffusers", "transformers", "compel", "genaibook"):
        N[f"v_{k}"] = req[k]
    env = json.load(open(RERUN / "env.json"))["versions"]
    for k in ("torch", "diffusers", "transformers", "compel"):
        N[f"rr_v_{k}"] = env[k].split("+")[0]
    return (N,)


def tex_row(cells):
    return " & ".join(cells) + r" \\"


def tables(N):
    T = {}
    # Table I: the five methods as run
    lines = [r"\begin{tabular}{@{}l l l r l p{4.7cm} l@{}}", r"\toprule",
             tex_row(["", "Method", "Checkpoint", "Size", "Steps; guidance", "Default settings", "Input"]), r"\midrule"]
    for lab, meth, ck, size, steps, dflt, inp in SETUP:
        lines.append(tex_row([lab, meth, ck, size, steps, dflt, inp]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_methods.tex"] = "\n".join(lines) + "\n"

    # Table II: the sweeps
    sweep_rows = {g: list(csv.DictReader(open(EXP / f"{SWEEP_CSV[g][0]}/{SWEEP_CSV[g][0]}.csv"))) for g in GROUPS}
    counts = {}
    for g in GROUPS:
        for r in sweep_rows[g]:
            k = r["sub_experiment"][:2]
            counts[k] = counts.get(k, 0) + 1
    lines = [r"\begin{tabular}{@{}l l p{2.45cm} r r@{}}", r"\toprule",
             tex_row(["", "Setting varied", "Values", "Seeds", "Runs"]), r"\midrule"]
    for k, g, label, vals in SWEEPS:
        lines.append(tex_row([k.upper(), label, vals, SWEEP_SEEDS[k], str(counts[k])]))
    lines += [r"\midrule", tex_row([r"\multicolumn{4}{@{}l}{Sweeps (Exps.\ 2 to 6)}", N["n_sweep"]]),
              r"\bottomrule", r"\end{tabular}"]
    T["table_sweeps.tex"] = "\n".join(lines) + "\n"

    # Table III: img2img strength
    st = TYPED["i2i_strength"]
    lines = [r"\begin{tabular}{@{}l" + "r" * len(st) + "@{}}", r"\toprule",
             tex_row(["Strength"] + st), r"\midrule",
             tex_row(["From input"] + [decs(x, 1) for x in TYPED["i2i_diff"]]),
             tex_row(["SSIM"] + [x[1:] for x in TYPED["i2i_ssim"]]),
             tex_row(["To 1.0"] + [decs(x, 1) for x in TYPED["i2i_to1"]]),
             r"\bottomrule", r"\end{tabular}"]
    T["table_img2img.tex"] = "\n".join(lines) + "\n"

    # Table IV: Compel 4B, March bracketed strings and the rerun's two arms
    tags = [w.replace(".", "") for w in WEIGHTS]
    lines = [r"\begin{tabular}{@{}l l " + "r" * len(WEIGHTS) + "@{}}", r"\toprule",
             tex_row(["", "Seed"] + WEIGHTS), r"\midrule"]
    for arm, name in (("bracket", "March"), ("blend", r"\texttt{blend}"), ("and", r"\texttt{and}")):
        lines.append(r"\multicolumn{" + str(2 + len(WEIGHTS)) + r"}{@{}l}{\emph{" + name + r"}} \\")
        for key, label in (("d", "Change"), ("v", "CLIP style"), ("c", "CLIP content")):
            for seed in ("42", "123"):
                vals = [N[f"{arm}_{key}_{seed}_{t}"] for t in tags]
                if key in ("v", "c"):
                    vals = [v[1:] for v in vals]
                lines.append(tex_row([label if seed == "42" else "", seed] + vals))
        if arm != "and":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_compel.tex"] = "\n".join(lines) + "\n"

    # Table V: seed test and time at the defaults
    lines = [r"\begin{tabular}{@{}l r r r r r r@{}}", r"\toprule",
             tex_row(["Method", "RMS SD", "Mean SD", "MAD", "CV", "Time, s", "First, s"]), r"\midrule"]
    for g in "eabcd":
        lines.append(tex_row([METHOD[g] + ("$^*$" if g == "e" else ""), N[f"seed_rms_{g}"], N[f"seed_msd_{g}"],
                              N[f"seed_mad_{g}"], N[f"seed_cv_{g}"], f"{N[f'dft_{g}']} ({N[f'dft_sd_{g}']})",
                              N[f"first_{g}"]]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_seed.tex"] = "\n".join(lines) + "\n"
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
