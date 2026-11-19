# make_numbers.py
# Writes the numbers, tables, and plot data used by main.tex from the committed result files, so that
# the numbers in the paper are not typed by hand. The settings in SETUP come from the code
# (kamp_hw13.py); the paper's "Reproducing the results" section lists them.
#
# Inputs (relative to the project folder):
#   hw13_experiments/exp{1,2,3,4,6,7}_*/*.csv    the logged runs
#   hw13_experiments/measures/*.csv               measures of the saved images and clips
#                                                 (written by hw13_scripts/hw13_output_measures.py)
#   hw13_printouts/group_{a,c}_full_log.txt       run logs (session times)
#
# The measures files store rounded values (pixel change to 2 places, SSIM and histogram overlap to 4).
# Means are computed here from the per-image and per-pair rows, checked against the stored means, and
# rounded once. A printed value whose rounding could change within the stored precision stops the script.
#
# Outputs (in paper/): numbers.tex, table_runs.tex, table_blocks.tex, table_bark.tex, plot_sweep.tex,
# plot_bark.tex
#
# Usage (from the project folder or from paper/):
#     python paper/make_numbers.py
# Standard library only.

import csv
import math
import re
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
EX = ROOT / "hw13_experiments"
MS = EX / "measures"
LOGS = ROOT / "hw13_printouts"

# Settings from the code (kamp_hw13.py: model ids, seeds, steps, defaults; Bark texts).
SETUP = {
    "steps": 25, "res": 1024, "guidance": "5.0", "default_scale": "0.8", "bark_rate": 24, "asr_rate": 16,
}


# ---------------------------------------------------------------- helpers
def dec(x, n):
    """Round half up after removing float noise."""
    q = Decimal(1).scaleb(-n)
    return str(Decimal(repr(round(float(x), 10))).quantize(q, rounding=ROUND_HALF_UP))


AMBIGUOUS = []


class Ambiguous(Exception):
    pass


def safe(x, n, half_width):
    """Round x to n places, and stop if any value within +-half_width of x would print differently.

    half_width is the largest error that the stored rounding can leave in x."""
    if x == 0:
        return dec(0, n)
    a, b, c = dec(max(x - half_width, 0), n), dec(x, n), dec(x + half_width, n)
    if not (a == b == c):
        raise Ambiguous(f"rounding of {x} to {n} places depends on digits the file does not keep ({a}, {b}, {c})")
    return b


def m_(x, n, half):
    """A mean of stored values: n places, or one fewer if the stored precision cannot settle the nth."""
    try:
        return safe(x, n, half)
    except Ambiguous as e:
        AMBIGUOUS.append(str(e))
        return safe(x, n - 1, half)


def s_(x, n, half, places):
    """A single stored value: n places, or the value as stored (places) if rounding it is not settled."""
    try:
        return safe(float(x), n, half)
    except Ambiguous as e:
        AMBIGUOUS.append(str(e))
        return dec(x, places)


def rows(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))


def mean(v):
    v = list(v)
    return sum(v) / len(v)


def sd(v):
    v = list(v)
    m = mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


def linfit(x, y):
    mx, my = mean(x), mean(y)
    sxx = sum((a - mx) ** 2 for a in x)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    syy = sum((b - my) ** 2 for b in y)
    slope = sxy / sxx
    return my - slope * mx, slope, sxy * sxy / (sxx * syy)


def tex_row(cells):
    return " & ".join(cells) + r" \\"


def session(path):
    t = open(path, encoding="utf-8").read()
    s = re.search(r"\[SESSION START\] (\S+)", t).group(1)
    e = re.search(r"\[SESSION END\] (\S+)", t).group(1)
    return datetime.fromisoformat(s), datetime.fromisoformat(e)


def md(t):
    return f"{t.strftime('%B')} {t.day}"


def words(t):
    return len(t.split())


def edits(ref, hyp):
    """Word edit distance after the run code's normalization (lowercase, punctuation deleted)."""
    norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", str(s).lower().strip())).strip().split()
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[-1], len(r)


# Half-widths of the stored rounding.
P2 = 0.005       # pixel change, 2 places
P4 = 0.00005     # SSIM and histogram overlap, 4 places
P3 = 0.0005      # Laplacian, 3 places (logged times are the record itself and are averaged as logged)


def compute():
    N = {k: str(v) for k, v in SETUP.items()}

    # ------------------------------------------------------------ the logged runs
    e1 = rows(EX / "exp1_baselines/exp1_baselines.csv")
    e2 = rows(EX / "exp2_ga18b_scale/exp2_ga18b_scale.csv")
    e3 = rows(EX / "exp3_ga18c_blocks/exp3_ga18c_blocks.csv")
    e4 = rows(EX / "exp4_text_image_interaction/exp4_text_image_interaction.csv")
    e6 = rows(EX / "exp6_ga19c_tts/exp6_ga19c_tts.csv")
    e7 = rows(EX / "exp7_seed_sensitivity/exp7_seed_sensitivity.csv")
    img1 = [r for r in e1 if r["script"] in ("GA18B", "GA18C")]
    img7 = [r for r in e7 if r["output_type"] == "image"]
    n_img = {"1": len(img1), "2": len(e2), "3": len(e3), "4": len(e4), "7": len(img7)}
    for k, v in n_img.items():
        N[f"n_img_e{k}"] = str(v)
    N["n_img"] = str(sum(n_img.values()))
    sub = lambda rs, s: [r for r in rs if r["sub_experiment"] == s]
    for s in ("2a", "2b", "2c"):
        N[f"n_{s}"] = str(len(sub(e2, s)))
    for s in ("3a", "3b", "3c", "3d", "3e"):
        N[f"n_{s}"] = str(len(sub(e3, s)))
    for s in ("4a", "4b", "4c", "4d", "4e"):
        N[f"n_{s}"] = str(len(sub(e4, s)))
    # distinct block configurations in Exp 3, and settings counting prompt and reference
    cfgs = {r["block_level_scale_config"] for r in e3}
    N["n_block_cfg"] = str(len(cfgs))
    N["n_block_settings"] = str(len({(r["block_level_scale_config"], r["prompt"], r["reference_image"]) for r in e3}))

    # every image in the run logs, and distinct files by MD5
    im = rows(MS / "image_measures.csv")
    assert len(im) == sum(n_img.values())
    log_a = open(LOGS / "group_a_full_log.txt", encoding="utf-8").read()
    assert log_a.count("[IMG]") == len(im)
    md5s = {}
    for r in im:
        md5s.setdefault(r["md5"], []).append(r)
    N["n_img_distinct"] = str(len(md5s))
    N["n_img_repeats"] = str(len(im) - len(md5s))
    N["n_img_repeat_groups"] = str(sum(len(v) > 1 for v in md5s.values()))
    N["n_default_copies"] = str(max(len(v) for v in md5s.values()))
    # repeats of one setting and seed (one reference per group) against the scale-0.0 files that 2A and 2B share
    same = [v for v in md5s.values() if len(v) > 1 and len({r["reference_image"] for r in v}) == 1]
    cross = [v for v in md5s.values() if len(v) > 1 and len({r["reference_image"] for r in v}) > 1]
    N["n_img_rep_set"] = str(sum(len(v) - 1 for v in same))
    N["n_img_rep_set_groups"] = str(len(same))
    N["n_img_rep_zero"] = str(sum(len(v) - 1 for v in cross))
    assert all({r["sub_experiment"] for r in v} == {"2a", "2b"} for v in cross)
    assert int(N["n_img_rep_set"]) + int(N["n_img_rep_zero"]) == int(N["n_img_repeats"])
    # the GA18C default at seed 42 is the file saved most often
    top = max(md5s.values(), key=len)
    assert all(r["seed"] == "42" and r["reference_image"] == "mamoeiro" for r in top)
    # scale 0.0 ignores the reference: the 2A and 2B outputs are the same files for both seeds
    z = {(r["sub_experiment"], r["seed"]): r["md5"] for r in im if r["sub_experiment"] in ("2a", "2b") and r["condition"] == "scale=0.00"}
    same = [s for s in ("42", "123") if z[("2a", s)] == z[("2b", s)]]
    assert len(same) == 2
    N["n_zero_same"] = str(len(same))

    # session times (the Colab machine's clock)
    sa, ea = session(LOGS / "group_a_full_log.txt")
    sc, ec = session(LOGS / "group_c_full_log.txt")
    N["date_a"], N["date_c"] = md(sa), md(sc)
    N["ta_start"], N["ta_end"] = sa.strftime("%H:%M"), ea.strftime("%H:%M")
    N["tc_start"], N["tc_end"] = sc.strftime("%H:%M"), ec.strftime("%H:%M")
    N["wall_a_min"] = str(int((ea - sa).total_seconds() // 60))
    N["wall_a_s"] = str(int((ea - sa).total_seconds() % 60))

    # ------------------------------------------------------------ uniform scale (2A, 2B, 4A)
    cmp_ = rows(MS / "image_comparisons.csv")
    sweeps = {(r["sub_experiment"], float(r["scale"])): r for r in rows(MS / "scale_sweeps.csv")}

    def by_scale(subx, key):
        """Per-scale mean over seeds of a per-image measure against the reference."""
        out = {}
        for r in im:
            if r["sub_experiment"] == subx:
                out.setdefault(float(r["condition"].split("=")[1]), []).append(float(r[key]))
        return {s: mean(v) for s, v in sorted(out.items())}

    def pairs(comparison):
        out = {}
        for r in cmp_:
            if r["comparison"] == comparison:
                out.setdefault(float(r["condition_a"].split("=")[1]), []).append(float(r["diff"]))
        return {s: mean(v) for s, v in sorted(out.items())}

    sweep = {}
    for subx in ("2a", "2b", "4a"):
        hist = by_scale(subx, "hist_overlap_reference")
        ssim = by_scale(subx, "ssim_reference")
        dref = by_scale(subx, "diff_reference")
        top = pairs(f"{subx} to top scale")
        first = pairs(f"{subx} to first scale")
        prev = pairs(f"{subx} to previous scale")
        for s in hist:
            w = sweeps[(subx, s)]
            assert abs(hist[s] - float(w["hist_overlap_reference"])) < 1e-4
            assert abs(ssim[s] - float(w["ssim_reference"])) < 1e-4
            assert abs(dref[s] - float(w["diff_reference"])) < 0.005 + 1e-9
            assert abs(top[s] - float(w["diff_top_scale"])) < 1e-4
            assert abs(first[s] - float(w["diff_first_scale"])) < 1e-4
            if s in prev:
                assert abs(prev[s] - float(w["diff_previous_scale"])) < 1e-4
        sweep[subx] = dict(hist=hist, ssim=ssim, dref=dref, top=top, first=first, prev=prev)
        for s in hist:
            t = f"{int(round(s * 10)):02d}"
            # per-scale keys: a value whose rounding the stored precision cannot settle gets no key
            for key, d, n, h in (("hist", hist, 2, P4), ("top", top, 1, P2), ("first", first, 1, P2),
                                 ("ssim", ssim, 2, P4), ("prev", prev, 1, P2)):
                if s in d:
                    try:
                        N[f"{subx}_{key}_{t}"] = safe(d[s], n, h)
                    except Ambiguous as e:
                        AMBIGUOUS.append(f"{subx}_{key}_{t}: {e}")
        N[f"{subx}_dref_lo"] = safe(min(dref.values()), 1, P2)
        N[f"{subx}_dref_hi"] = safe(max(dref.values()), 1, P2)
    a = sweep["2a"]
    low = [a["prev"][s] for s in a["prev"] if s <= 0.4 + 1e-9]
    high = [a["prev"][s] for s in a["prev"] if s >= 0.7 - 1e-9]
    N["a_step_low_lo"], N["a_step_low_hi"] = safe(min(low), 1, P2), safe(max(low), 1, P2)
    N["a_step_high_lo"], N["a_step_high_hi"] = safe(min(high), 1, P2), safe(max(high), 1, P2)
    assert len(low) == 4 and len(high) == 4
    assert max(high) < min(low)   # the mean step is smaller from 0.6 up
    # 2B (steps of 0.2): the mean step is smaller from 0.6 up as well (conclusion)
    pb = sweep["2b"]["prev"]
    assert max(pb[0.8], pb[1.0]) < min(pb[0.2], pb[0.4])
    # SSIM with the reference never rises along the 2A sweep
    ss = list(a["ssim"].values())
    N["a_ssim_rises"] = str(sum(y > x for x, y in zip(ss, ss[1:])))
    # the one rise is from 0.4 to 0.5
    assert [i for i, (x, y) in enumerate(zip(ss, ss[1:])) if y > x] == [4]
    # 4A: pixel change per 0.2 step, and the halving between 0.4 and 0.6
    p4 = sweep["4a"]["prev"]
    N["d_step_lo"] = safe(min(p4[s] for s in (0.2, 0.4, 0.6)), 1, P2)
    N["d_step_hi"] = safe(max(p4[s] for s in (0.2, 0.4, 0.6)), 1, P2)
    assert max(p4[0.8], p4[1.0]) < min(p4[s] for s in (0.2, 0.4, 0.6))
    # 4A: by 0.4 the image is most of the way from its 0.0 output (mean change from 0.0 over half that at 1.0), and
    # the change from the 1.0 output drops most between 0.4 and 0.6, at both seeds
    f4 = sweep["4a"]["first"]
    assert f4[0.4] > 0.5 * f4[1.0]
    top4 = {(r["seed"], float(r["condition_a"].split("=")[1])): float(r["diff"]) for r in cmp_ if r["comparison"] == "4a to top scale"}
    for seed in ("42", "123"):
        drop = {s: top4[(seed, round(s - 0.2, 1))] - top4[(seed, s)] for s in (0.2, 0.4, 0.6, 0.8, 1.0)}
        assert all(drop[0.6] > v for s, v in drop.items() if s != 0.6)

    # seeds at scale 0.0 (adapter off, three unrelated pictures) and the Exp 7 spread
    spread = {r["setting"][:10]: r for r in rows(MS / "seed_spread.csv")}
    zero = [float(r["diff"]) for r in cmp_ if r["comparison"] == "2a scale 0.00 seed pairs"]
    assert abs(mean(zero) - float(spread["2a scale 0"]["mean_pairwise_diff"])) < 1e-4
    N["zero_pair_diff"] = safe(mean(zero), 0, P2)
    zs = [float(r["ssim"]) for r in cmp_ if r["comparison"] == "2a scale 0.00 seed pairs"]
    assert abs(mean(zs) - float(spread["2a scale 0"]["mean_pairwise_ssim"])) < 1e-4
    N["zero_pair_ssim"] = safe(mean(zs), 3, P4)
    for tag, key in (("b", "exp7 GA18B"), ("c", "exp7 GA18C")):
        pr = [r for r in cmp_ if r["comparison"] == f"{key} seed pairs"]
        assert len(pr) == 28
        d, sm = mean(float(r["diff"]) for r in pr), mean(float(r["ssim"]) for r in pr)
        assert abs(d - float(spread[key[:10]]["mean_pairwise_diff"])) < 1e-4
        assert abs(sm - float(spread[key[:10]]["mean_pairwise_ssim"])) < 1e-4
        N[f"seed_diff_{tag}"] = safe(d, 0, P2)
        N[f"seed_ssim_{tag}"] = safe(sm, 3, P4)
        # the RMS of the per-pixel SD across seeds needs the images; the file keeps four places
        N[f"seed_rms_{tag}"] = safe(float(spread[key[:10]]["rms_sd"]), 1, P4)
    N["n_seed_pairs"] = str(len(pr))

    # ------------------------------------------------------------ steps (2C)
    st = {}
    for r in sub(e2, "2c"):
        st.setdefault(int(r["num_inference_steps"]), []).append(float(r["generation_time_sec"]))
    for k, v in st.items():
        N[f"t_steps{k}"] = dec(mean(v), 2)   # the 3-place means of two logged times end in a tie
    x = [int(r["num_inference_steps"]) for r in sub(e2, "2c")]
    y = [float(r["generation_time_sec"]) for r in sub(e2, "2c")]
    b0, b1, r2 = linfit(x, y)
    N["t_per_step"] = dec(b1, 3)
    N["t_steps_r2"] = dec(r2, 4)
    lap = {(r["seed"], r["condition"]): float(r["laplacian"]) for r in im if r["sub_experiment"] == "2c"}
    for s in ("42", "123"):
        for k in (10, 25, 50):
            N[f"lap_{s}_{k}"] = s_(lap[(s, f"steps={k}")], 2, P3, 3)
    later = [lap[(s, f"steps={k}")] for s in ("42", "123") for k in (25, 50)]
    N["lap_later_lo"], N["lap_later_hi"] = s_(min(later), 2, P3, 3), s_(max(later), 2, P3, 3)
    assert min(lap[(s, "steps=10")] for s in ("42", "123")) > max(later)
    # 10 and 50 steps against the same seed's 25-step image. The by-eye reading (layout changed only at 10 steps,
    # seed 123) rests on the eye: the changes are close, and SSIM does not set that image apart from the other three.
    c2 = {(r["seed"], r["condition_a"]): r for r in cmp_ if r["comparison"] == "2c to 25 steps"}
    assert set(c2) == {(s, f"steps={k}") for s in ("42", "123") for k in (10, 50)}
    assert all(r["condition_b"] == "steps=25" for r in c2.values())
    c2d = [float(r["diff"]) for r in c2.values()]
    N["c2_d_lo"], N["c2_d_hi"] = dec(min(c2d), 2), dec(max(c2d), 2)   # single stored values, printed as stored
    c2s = float(c2[("123", "steps=10")]["ssim"])
    c2o = [float(r["ssim"]) for k, r in c2.items() if k != ("123", "steps=10")]
    assert min(c2o) < c2s < max(c2o)

    # ------------------------------------------------------------ block-level settings (Exp 3)
    off = {}
    for r in cmp_:
        if r["comparison"].startswith("3 to adapter off"):
            off[(r["condition_a"], r["seed"])] = (float(r["diff"]), float(r["ssim"]))
    hist3 = {(r["sub_experiment"], r["condition"], r["seed"]): float(r["hist_overlap_reference"]) for r in im}
    blocks = [  # label, (sub, condition) for the per-image histogram, key prefix
        ("Adapter off (3B \\texttt{block\\_2})", ("3b", "block=block_2"), "off"),
        ("Layer 1 only", ("3a", "layers=100"), "l100"),
        ("Layer 2 only (default)", ("3a", "layers=010"), "l010"),
        ("Layer 3 only", ("3a", "layers=001"), "l001"),
        ("Layers 1 and 2", ("3a", "layers=110"), "l110"),
        ("Layers 2 and 3", ("3a", "layers=011"), "l011"),
        ("All three layers", ("3a", "layers=111"), "l111"),
        ("Layer 2 of up block 1", ("3b", "block=block_1"), "b1"),
        ("Layer 2 at 0.25", ("3c", "active_scale=0.25"), "s025"),
        ("Layer 2 at 0.5", ("3c", "active_scale=0.50"), "s050"),
        ("Layer 2 at 0.75", ("3c", "active_scale=0.75"), "s075"),
        ("Layer 2 at 1.5", ("3c", "active_scale=1.50"), "s150"),
    ]
    T = {}
    lines = [r"\begin{tabular}{@{}l r r r r@{}}", r"\toprule",
             tex_row(["Setting", r"\multicolumn{2}{c}{Change from off}",
                      r"\multicolumn{2}{c}{Overlap, painting}"]),
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             tex_row(["", "42", "123", "42", "123"]), r"\midrule"]
    for label, (sx, cond), key in blocks:
        cells = [label]
        for s in ("42", "123"):
            if key == "off":
                cells.append("0")
                N[f"blk_{key}_{s}"] = "0"
            else:
                d = off[(f"{sx} {cond}", s)][0]
                N[f"blk_{key}_{s}"] = dec(d, 2)   # as stored
                N[f"blk_{key}_ssim_{s}"] = s_(off[(f'{sx} {cond}', s)][1], 2, P4, 4)
                cells.append(N[f"blk_{key}_{s}"])
        for s in ("42", "123"):
            N[f"hist_{key}_{s}"] = s_(hist3[(sx, cond, s)], 2, P4, 4)
            cells.append(N[f"hist_{key}_{s}"])
        lines.append(tex_row(cells))
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_blocks.tex"] = "\n".join(lines) + "\n"
    # the default and the 3B block_0 and 3C 1.0 images are the same file
    assert off[("3a layers=010", "42")] == off[("3b block=block_0", "42")] == off[("3c active_scale=1.00", "42")]
    # layer pairs (three seeds)
    lp = {}
    for r in cmp_:
        if r["comparison"] == "3a layer pairs":
            lp.setdefault((r["condition_a"], r["condition_b"]), []).append(float(r["diff"]))
    for (ca, cb), v in lp.items():
        k = ca.split("=")[1] + "_" + cb.split("=")[1]
        N[f"lp_{k}_lo"], N[f"lp_{k}_hi"] = s_(min(v), 1, P2, 2), s_(max(v), 1, P2, 2)
    # settings without the middle layer: range of change from adapter off
    nomid = [off[(c, s)][0] for c in ("3a layers=100", "3a layers=001") for s in ("42", "123")]
    N["nomid_lo"], N["nomid_hi"] = s_(min(nomid), 1, P2, 2), s_(max(nomid), 1, P2, 2)
    withmid = [off[(c, s)][0] for c in ("3a layers=010", "3a layers=110", "3a layers=011", "3a layers=111") for s in ("42", "123")]
    N["mid_lo"], N["mid_hi"] = s_(min(withmid), 1, P2, 2), s_(max(withmid), 1, P2, 2)
    hm = [hist3[("3a", c, s)] for c in ("layers=010", "layers=110", "layers=011", "layers=111") for s in ("42", "123", "456")]
    hn = [hist3[("3a", c, s)] for c in ("layers=100", "layers=001") for s in ("42", "123", "456")]
    N["hist_mid_lo"], N["hist_mid_hi"] = s_(min(hm), 2, P4, 4), s_(max(hm), 2, P4, 4)
    N["hist_nomid_lo"], N["hist_nomid_hi"] = s_(min(hn), 2, P4, 4), s_(max(hn), 2, P4, 4)
    N["hist_off_lo"] = s_(min(hist3[("3b", "block=block_2", s)] for s in ("42", "123")), 2, P4, 4)
    N["hist_off_hi"] = s_(max(hist3[("3b", "block=block_2", s)] for s in ("42", "123")), 2, P4, 4)
    # statements in the text about Exp 3: the highest overlap per 3A seed; 3C rises with the scale
    best = {s: max(("layers=" + c for c in ("100", "010", "001", "110", "011", "111")), key=lambda c: hist3[("3a", c, s)])
            for s in ("42", "123", "456")}
    assert best == {"42": "layers=111", "123": "layers=111", "456": "layers=110"}
    # the overlap rises in most cases as a layer is added (one layer to two, two to three; three seeds)
    adds = [("010", "110"), ("010", "011"), ("100", "110"), ("001", "011"), ("110", "111"), ("011", "111")]
    rises = sum(hist3[("3a", "layers=" + b, s)] > hist3[("3a", "layers=" + a, s)] for a, b in adds for s in ("42", "123", "456"))
    assert rises > len(adds) * 3 / 2
    for s in ("42", "123"):
        ch = [off[(f"3c active_scale={v}", s)][0] for v in ("0.25", "0.50", "0.75", "1.00", "1.50")]
        assert ch == sorted(ch)
        ov = [hist3[("3c", f"active_scale={v}", s)] for v in ("0.25", "0.50", "0.75", "1.00")]
        assert ov == sorted(ov)
    # 3D and 4D histogram overlap with the painting
    for subx, cond, key in (("3d", "prompt=a mountain landscape at sunset", "mtn"), ("3d", "prompt=a portrait of an old man", "old"),
                            ("3d", "prompt=a futuristic cityscape", "city"), ("4d", "prompt=a beautiful sunset over the ocean", "sun")):
        v = [hist3[(subx, cond, s)] for s in ("42", "123")]
        N[f"hist_{key}_lo"], N[f"hist_{key}_hi"] = s_(min(v), 2, P4, 4), s_(max(v), 2, P4, 4)

    # ------------------------------------------------------------ uniform against one layer (4E)
    ue = {r["seed"]: float(r["diff"]) for r in cmp_ if r["comparison"] == "4e uniform to block-level"}
    for s, v in ue.items():
        N[f"ue_{s}"] = s_(v, 1, P2, 2)
    for mode in ("uniform", "block"):
        v = [hist3[("4e", f"mode={mode}", s)] for s in ("42", "123", "456")]
        N[f"ue_hist_{mode}_lo"], N[f"ue_hist_{mode}_hi"] = s_(min(v), 2, P4, 4), s_(max(v), 2, P4, 4)
    uni = [r for r in e4 if r["sub_experiment"] == "4e" and r["conditioning_mode"] == "uniform"]
    assert {r["ip_adapter_scale"] for r in uni} == {"0.5"}
    N["ue_scale"] = "0.5"

    # ------------------------------------------------------------ image timing
    t2a = {}
    for r in sub(e2, "2a"):
        t2a.setdefault(float(r["ip_adapter_scale"]), []).append(float(r["generation_time_sec"]))
    m2a = {s: mean(v) for s, v in t2a.items()}
    N["t2a_mean"] = dec(mean(float(r["generation_time_sec"]) for r in sub(e2, "2a")), 3)
    N["t2a_zero"] = dec(m2a[0.0], 3)
    assert m2a[0.0] == min(m2a.values())   # scale 0.0 was the fastest setting
    smax = max(m2a, key=m2a.get)
    N["t2a_max"], N["t2a_max_scale"] = dec(m2a[smax], 3), dec(smax, 1)
    others = [v for s, v in m2a.items() if s > 0]
    N["t2a_pos_lo"], N["t2a_pos_hi"] = dec(min(others), 3), dec(max(others), 3)
    t3 = [float(r["generation_time_sec"]) for r in e3]
    N["t3_mean"], N["t3_lo"], N["t3_hi"] = dec(mean(t3), 3), dec(min(t3), 3), dec(max(t3), 3)
    N["t3_faster_pct"] = dec(100 * (1 - mean(t3) / mean(float(r["generation_time_sec"]) for r in sub(e2, "2a"))), 0)
    t4 = {}
    for r in sub(e4, "4a"):
        t4.setdefault(float(r["ip_adapter_scale"]), []).append(float(r["generation_time_sec"]))
    N["t4a_zero"] = dec(mean(t4[0.0]), 3)
    N["t4a_pos_lo"] = dec(min(mean(v) for s, v in t4.items() if s > 0), 3)
    N["t4a_pos_hi"] = dec(max(mean(v) for s, v in t4.items() if s > 0), 3)
    N["t_first_b"] = dec(float(next(r for r in e1 if r["script"] == "GA18B")["generation_time_sec"]), 3)
    tb7 = [float(r["generation_time_sec"]) for r in img7 if r["script"] == "GA18B"]
    tc7 = [float(r["generation_time_sec"]) for r in img7 if r["script"] == "GA18C"]
    N["t7b_mean"], N["t7b_sd"] = dec(mean(tb7), 3), dec(sd(tb7), 3)
    N["t7c_mean"], N["t7c_sd"] = dec(mean(tc7), 3), dec(sd(tc7), 4)
    allimg = [float(r["generation_time_sec"]) for rr in (img1, e2, e3, e4, img7) for r in rr]
    N["t_img_sum"] = dec(sum(allimg), 1)

    # ------------------------------------------------------------ Bark
    bc = rows(MS / "bark_clips.csv")
    assert len(bc) == open(LOGS / "group_c_full_log.txt", encoding="utf-8").read().count("[AUDIO]")
    # WAV durations: the file keeps 4 places of samples / 24,000, which fits two or three sample counts; the nearest
    # one is used, and the duration fits printed below are the same from the stored durations (checked after them)
    for r in bc:
        n = round(float(r["duration_sec"]) * 24000)
        assert abs(n / 24000 - float(r["duration_sec"])) < 5e-5
        r["dur"] = n / 24000
        r["t"] = float(r["generation_time_sec"])
        r["rms"] = float(r["rms"])
        if r["logged_duration_sec"]:
            assert abs(float(r["logged_duration_sec"]) - r["dur"]) < 5e-4
    assert {r["sample_rate"] for r in bc} == {"24000"}
    N["n_clips"] = str(len(bc))
    groups = {}
    for r in bc:
        groups.setdefault(r["md5"], []).append(r)
    N["n_clips_distinct"] = str(len(groups))
    N["n_clip_repeats"] = str(len(bc) - len(groups))
    N["n_clip_repeat_groups"] = str(sum(len(v) > 1 for v in groups.values()))
    N["n_e6_distinct"] = str(len({r["md5"] for r in bc if r["experiment"] == "exp6"}))
    N["n_e6"] = str(sum(r["experiment"] == "exp6" for r in bc))
    gap = max((datetime.fromisoformat(v[-1]["timestamp"]) - datetime.fromisoformat(v[0]["timestamp"])).total_seconds()
              for v in groups.values() if len(v) > 1)
    N["rep_gap_min"] = str(int(gap // 60))
    # Exp 7 seeds that are not already in 6A
    s6a = {r["seed"] for r in bc if r["sub_experiment"] == "6a"}
    N["n_e7_new"] = str(sum(r["experiment"] == "exp7" and r["seed"] not in s6a for r in bc))
    for r in bc:
        if r["experiment"] == "exp7" and r["seed"] in s6a:
            assert any(q["md5"] == r["md5"] for q in bc if q["sub_experiment"] == "6a" and q["seed"] == r["seed"])

    def stats(sel, tag):
        d = [r["dur"] for r in sel]
        t = [r["t"] for r in sel]
        N[f"{tag}_n"] = str(len(sel))
        N[f"{tag}_dur_lo"], N[f"{tag}_dur_hi"] = dec(min(d), 3), dec(max(d), 3)
        N[f"{tag}_dur_mean"] = dec(mean(d), 3)
        N[f"{tag}_t_mean"] = dec(mean(t), 3)
        N[f"{tag}_t_lo"], N[f"{tag}_t_hi"] = dec(min(t), 3), dec(max(t), 3)
        if len(sel) > 2:
            N[f"{tag}_dur_sd"] = dec(sd(d), 3)
            N[f"{tag}_dur_cv"] = dec(100 * sd(d) / mean(d), 1)
            N[f"{tag}_t_sd"] = dec(sd(t), 3)
            N[f"{tag}_t_cv"] = dec(100 * sd(t) / mean(t), 1)
        rm = [r["rms"] for r in sel]
        N[f"{tag}_rms_lo"], N[f"{tag}_rms_hi"] = dec(min(rm), 3), dec(max(rm), 3)
        N[f"{tag}_rms_mean"] = dec(mean(rm), 3)
        return d, t

    stats([r for r in bc if r["sub_experiment"] == "6a"], "b6a")
    stats([r for r in bc if r["experiment"] == "exp7"], "b7")
    a6 = [r["rms"] for r in bc if r["sub_experiment"] == "6a"]
    N["b6a_rms_ratio"] = dec(max(a6) / min(a6), 1)
    texts = {"6b": ("short", "medium", "long"), "6c": ("conversational", "technical", "proper_nouns")}
    for sx, cats in texts.items():
        for c in cats:
            stats([r for r in bc if r["sub_experiment"] == sx and r["text_category"] == c], f"b{c[:4]}")
    # the 6B medium clips are the 6A seed 42 and 123 files
    for s in ("42", "123"):
        m6b = next(r["md5"] for r in bc if r["sub_experiment"] == "6b" and r["text_category"] == "medium" and r["seed"] == s)
        assert m6b == next(r["md5"] for r in bc if r["sub_experiment"] == "6a" and r["seed"] == s)
    # 6D repeats 6B and 6C at seed 42
    for r in bc:
        if r["sub_experiment"] == "6d":
            assert any(q["md5"] == r["md5"] for q in bc if q["sub_experiment"] in ("6b", "6c") and q["seed"] == "42")
    first = next(r for r in bc if r["first_call"] == "True")
    N["b_first_t"], N["b_first_dur"] = dec(first["t"], 3), dec(first["dur"], 3)
    N["b_first_spas"] = dec(first["t"] / first["dur"], 2)
    rest = [r for r in bc if r["first_call"] != "True"]
    spas = sorted(r["t"] / r["dur"] for r in rest)
    N["b_spas_lo"], N["b_spas_hi"] = dec(spas[0], 2), dec(spas[-1], 2)
    N["b_spas_med"] = dec((spas[13] + spas[14]) / 2, 2)
    assert len(spas) == 28
    fits = {(r["calls"], r["predictor"]): r for r in rows(MS / "bark_time_fit.csv")}
    for label, sel, tag in (("calls after the first", rest, "r"), ("all calls", bc, "a")):
        i0, s1, r2 = linfit([r["dur"] for r in sel], [r["t"] for r in sel])
        f = fits[(label, "duration_sec")]
        assert abs(i0 - float(f["intercept_sec"])) < 2e-3 and abs(s1 - float(f["slope"])) < 2e-4 and abs(r2 - float(f["r_squared"])) < 2e-4
        N[f"fit_{tag}_icpt"], N[f"fit_{tag}_slope"] = dec(i0, 2), dec(s1, 2)
        N[f"fit_{tag}_r2"] = dec(r2, 4) if tag == "r" else dec(r2, 3)
        N[f"fit_{tag}_n"] = str(len(sel))
    # against word count (the measures file records each text's words)
    for label, sel, tag in (("calls after the first", rest, "r"), ("all calls", bc, "a")):
        i0, s1, r2 = linfit([int(r["words"]) for r in sel], [r["t"] for r in sel])
        assert abs(r2 - float(fits[(label, "words")]["r_squared"])) < 2e-4
        N[f"fitw_{tag}_r2"] = dec(r2, 2)
    N["b_rt_factor"] = dec(1 / linfit([r["dur"] for r in rest], [r["t"] for r in rest])[1], 2)  # from the unrounded slope
    # the same printed fits from the stored 4-place durations
    for sel, tag in ((rest, "r"), (bc, "a")):
        i0, s1, r2 = linfit([float(r["duration_sec"]) for r in sel], [r["t"] for r in sel])
        assert (dec(i0, 2), dec(s1, 2), dec(r2, 4 if tag == "r" else 3)) == (N[f"fit_{tag}_icpt"], N[f"fit_{tag}_slope"], N[f"fit_{tag}_r2"])
        if tag == "r":
            assert dec(1 / s1, 2) == N["b_rt_factor"]
    # clip lengths across texts against every clip of the 17-word text (all seeds): the 4-word clips and most of the
    # 6C clips are shorter, and one 30-word clip is longer
    lady = [r["dur"] for r in bc if r["words"] == "17"]
    word = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
    s6 = [r for r in bc if r["sub_experiment"] == "6b" and r["words"] == "4"]
    assert len(s6) == 2 and all(r["dur"] < min(lady) for r in s6)
    c6 = [r for r in bc if r["sub_experiment"] == "6c"]
    assert len(c6) == 6 and {r["words"] for r in c6} == {"13", "14"}
    N["b6c_shorter"] = word[sum(r["dur"] < min(lady) for r in c6)]
    l6 = [r for r in bc if r["sub_experiment"] == "6b" and r["words"] == "30"]
    assert len(l6) == 2 and not any(r["dur"] < min(lady) for r in l6)
    N["b6b_long_longer"] = word[sum(r["dur"] > max(lady) for r in l6)]
    # each text and seed gave one file (the text from the run CSVs, joined by file name)
    text_of = {Path(r["output_path"]).name: r["input_text"] for r in e1 + e6 if r["output_path"].endswith(".wav")}
    text_of.update({Path(r["output_path"]).name: r["prompt"] for r in e7 if r["output_type"] == "audio"})
    texts_seeds = {}
    for r in bc:
        texts_seeds.setdefault((text_of[Path(r["file"]).name], r["seed"]), set()).add(r["md5"])
    assert all(len(v) == 1 for v in texts_seeds.values())
    b7 = [r for r in bc if r["experiment"] == "exp7"]
    mx, my = mean(r["dur"] for r in b7), mean(r["t"] for r in b7)
    rr = sum((r["dur"] - mx) * (r["t"] - my) for r in b7) / math.sqrt(
        sum((r["dur"] - mx) ** 2 for r in b7) * sum((r["t"] - my) ** 2 for r in b7))
    N["b7_r"] = dec(rr, 3)
    N["t_bark_sum"] = dec(sum(r["t"] for r in bc), 1)
    N["t_bark_mean"] = dec(mean(r["t"] for r in bc), 3)

    # round trip (6D): Bark at seed 42, resampled to 16 kHz, transcribed by Whisper-medium
    rt = [r for r in e6 if r["sub_experiment"] == "6d"]
    N["n_rt"] = str(len(rt))
    rtrows = []
    for r in rt:
        e, n = edits(r["input_text"], r["round_trip_transcription"])
        assert abs(e / n - float(r["round_trip_wer"])) < 5e-4
        tag = r["text_category"][:4]
        N[f"rt_{tag}_err"], N[f"rt_{tag}_words"], N[f"rt_{tag}_wer"] = str(e), str(n), dec(e / n, 3)
        rtrows.append((r, e, n))
    # the technical transcript's errors by kind (substituted and inserted words), from one minimal alignment
    tech = next(r for r in rt if r["text_category"] == "technical")
    norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", str(s).lower().strip())).strip().split()
    ref, hyp = norm(tech["input_text"]), norm(tech["round_trip_transcription"])
    D = [[i + j if i * j == 0 else 0 for j in range(len(hyp) + 1)] for i in range(len(ref) + 1)]
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, kinds = len(ref), len(hyp), {"sub": 0, "ins": 0, "del": 0}
    while i or j:
        if i and j and D[i][j] == D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            kinds["sub"] += ref[i - 1] != hyp[j - 1]
            i, j = i - 1, j - 1
        elif j and D[i][j] == D[i][j - 1] + 1:
            kinds["ins"], j = kinds["ins"] + 1, j - 1
        else:
            kinds["del"], i = kinds["del"] + 1, i - 1
    assert sum(kinds.values()) == int(N["rt_tech_err"]) and kinds["del"] == 0
    N["rt_tech_sub"], N["rt_tech_ins"] = word[kinds["sub"]], word[kinds["ins"]]
    for r in e6:
        if r["sub_experiment"] in ("6a", "6b", "6c"):
            assert r["round_trip_transcription"] == ""

    # Bark table
    lines = [r"\begin{tabular}{@{}l l r r r@{}}", r"\toprule",
             tex_row(["Set", "Text (words)", "Dur., s", "Time, s", "RMS"]), r"\midrule"]
    def lab(c):
        return {"short": "Short (4)", "medium": "Ladybug (17)", "long": "Long (30)", "conversational": "Conversational (14)",
                "technical": "Technical (13)", "proper_nouns": "Proper nouns (13)"}[c]
    def rng(sel, f, n):
        v = [f(r) for r in sel]
        return f"{dec(min(v), n)}--{dec(max(v), n)}"
    s6a = [r for r in bc if r["sub_experiment"] == "6a"]
    lines.append(tex_row(["6A", "Ladybug (17)", rng(s6a, lambda r: r["dur"], 2), rng(s6a, lambda r: r["t"], 1),
                          rng(s6a, lambda r: r["rms"], 3)]))
    for sx, cats in texts.items():
        first_row = True
        for c in cats:
            sel = [r for r in bc if r["sub_experiment"] == sx and r["text_category"] == c]
            sel.sort(key=lambda r: int(r["seed"]))
            d = " / ".join(dec(r["dur"], 2) for r in sel)
            t = " / ".join(dec(r["t"], 1) for r in sel)
            rm = " / ".join(dec(r["rms"], 3) for r in sel)
            lines.append(tex_row([sx.upper() if first_row else "", lab(c), d, t, rm]))
            first_row = False
    lines.append(tex_row(["7", "Ladybug (17)", rng(b7, lambda r: r["dur"], 2), rng(b7, lambda r: r["t"], 1),
                          rng(b7, lambda r: r["rms"], 3)]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_bark.tex"] = "\n".join(lines) + "\n"

    # ------------------------------------------------------------ runs table
    def seeds_of(rs):
        s = sorted({int(r["seed"]) for r in rs})
        return ", ".join(str(x) for x in s) if len(s) <= 3 else f"{len(s)} seeds"
    R = [
        ("1", "Defaults (GA18B, GA18C, GA19C)", "--", seeds_of(img1), str(len(img1)) + " + 1"),
        ("2A", "Uniform scale, photo", "0.0, 0.1, \\ldots, 1.0", seeds_of(sub(e2, "2a")), N["n_2a"]),
        ("2B", "Uniform scale, painting", "0.0, 0.2, \\ldots, 1.0", seeds_of(sub(e2, "2b")), N["n_2b"]),
        ("2C", "Steps (scale 0.8, photo)", "10, 25, 50", seeds_of(sub(e2, "2c")), N["n_2c"]),
        ("3A", "Active layers of up block 0", "6 patterns", seeds_of(sub(e3, "3a")), N["n_3a"]),
        ("3B", "Block (middle layer)", "up 0, 1, 2", seeds_of(sub(e3, "3b")), N["n_3b"]),
        ("3C", "Scale on the middle layer", "0.25, 0.5, 0.75, 1.0, 1.5", seeds_of(sub(e3, "3c")), N["n_3c"]),
        ("3D", "Prompt (GA18C setting)", "4 prompts", seeds_of(sub(e3, "3d")), N["n_3d"]),
        ("3E", "Reference (GA18C setting)", "painting, photo", seeds_of(sub(e3, "3e")), N["n_3e"]),
        ("4A", "Uniform scale with a prompt", "0.0, 0.2, \\ldots, 1.0", seeds_of(sub(e4, "4a")), N["n_4a"]),
        ("4B", "Prompt detail (scale 0.5)", "3 prompts", seeds_of(sub(e4, "4b")), N["n_4b"]),
        ("4C", "Prompt subject (scale 0.5)", "3 prompts", seeds_of(sub(e4, "4c")), N["n_4c"]),
        ("4D", "Prompt (GA18C setting)", "2 prompts", seeds_of(sub(e4, "4d")), N["n_4d"]),
        ("4E", "Uniform 0.5 against GA18C", "2 settings", seeds_of(sub(e4, "4e")), N["n_4e"]),
        ("6A", "Bark seed, one text", "5 seeds", "42--1024", N["b6a_n"]),
        ("6B", "Bark text length", "4, 17, 30 words", "42, 123", str(sum(r["sub_experiment"] == "6b" for r in bc))),
        ("6C", "Bark text kind", "3 texts", "42, 123", str(sum(r["sub_experiment"] == "6c" for r in bc))),
        ("6D", "Bark, then Whisper-medium", "3 texts", "42", N["n_rt"]),
        ("7", "Seed (GA18B, GA18C, Bark)", "8 seeds", "8 seeds", f"{len(img7)} + {len(b7)}"),
    ]
    lines = [r"\begin{tabular}{@{}l p{2.55cm} l l r@{}}", r"\toprule",
             tex_row(["Exp", "What varies", "Values", "Seeds", "Runs"]), r"\midrule"]
    for row in R:
        lines.append(tex_row(list(row)))
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_runs.tex"] = "\n".join(lines) + "\n"

    # ------------------------------------------------------------ plot data
    def coords(d):
        return " ".join(f"({s:.1f},{v:.4f})" for s, v in d.items())
    pl = [r"% Generated by make_numbers.py. Do not edit."]
    pl.append(r"\def\sweepAtop{" + coords(sweep["2a"]["top"]) + "}")
    pl.append(r"\def\sweepBtop{" + coords(sweep["2b"]["top"]) + "}")
    pl.append(r"\def\sweepDtop{" + coords(sweep["4a"]["top"]) + "}")
    pl.append(r"\def\sweepAhist{" + coords(sweep["2a"]["hist"]) + "}")
    pl.append(r"\def\sweepBhist{" + coords(sweep["2b"]["hist"]) + "}")
    pl.append(r"\def\sweepDhist{" + coords(sweep["4a"]["hist"]) + "}")
    T["plot_sweep.tex"] = "\n".join(pl) + "\n"
    seen = {first["md5"]}
    distinct, repeat = [], []
    for r in sorted(bc, key=lambda r: r["timestamp"]):
        if r["first_call"] == "True":
            continue
        (repeat if r["md5"] in seen else distinct).append(r)
        seen.add(r["md5"])
    pb = [r"% Generated by make_numbers.py. Do not edit."]
    c = lambda sel: " ".join(f"({r['dur']:.4f},{r['t']:.3f})" for r in sel)
    pb.append(r"\def\barkDistinct{" + c(distinct) + "}")
    pb.append(r"\def\barkRepeat{" + c(repeat) + "}")
    pb.append(r"\def\barkFirst{" + c([first]) + "}")
    i0, s1, _ = linfit([r["dur"] for r in rest], [r["t"] for r in rest])
    pb.append(r"\def\barkIcpt{" + f"{i0:.4f}" + "}")
    pb.append(r"\def\barkSlope{" + f"{s1:.4f}" + "}")
    T["plot_bark.tex"] = "\n".join(pb) + "\n"
    N["n_distinct_after_first"] = str(len(distinct))
    N["n_repeat_after_first"] = str(len(repeat))
    return N, T


def tables(N):
    return compute()[1]


def main():
    N, T = compute()
    lines = ["% Generated by make_numbers.py. Do not edit."]
    for k in sorted(N):
        name = "".join(ch for ch in k if ch.isalnum() or ch == "_")
        lines.append(f"\\expandafter\\def\\csname n@{name}\\endcsname{{{N[k]}}}")
    lines.append("\\newcommand{\\N}[1]{\\csname n@#1\\endcsname}")
    (PAPER / "numbers.tex").write_text("\n".join(lines) + "\n")
    for fn, t in T.items():
        (PAPER / fn).write_text(t)


if __name__ == "__main__":
    main()
