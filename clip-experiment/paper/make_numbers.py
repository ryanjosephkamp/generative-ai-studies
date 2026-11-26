# make_numbers.py
# Writes the numbers and tables used by main.tex from the committed result files, so that the
# numbers in the paper are not typed by hand. Exceptions are listed in the paper's "Reproducing
# the results" section: the values in TYPED below, and the settings read from study/config.json.
#
# Inputs (relative to the project folder):
#   results/results.csv                        the original run's log (six captions per photo)
#   study/photos.csv, captions.csv, near-misses.csv, conflicts.csv, config.json
#   study/results/scores/*.csv                 per-photo values (the unit of analysis)
#   study/results/tables/*.csv, *.json         bootstrap intervals, tests, calibration
#   study/results/candidates/*                 set counts and caption lengths
#   study/results/run_log.json                 stage times and versions
#
# Means and paired differences are recomputed from the per-photo rows and asserted against the
# summary tables, so every printed value is rounded once, from the full-precision value.
# Intervals and p-values come from the tables (they need the bootstrap). The one table that
# stores rounded values, candidates/tokens.csv (three decimals), is rounded to two only where
# the third decimal is not a 5.
#
# Outputs (in paper/): numbers.tex, table_original.tex, table_arms.tex, table_family.tex,
# table_far.tex, table_near.tex, table_calib.tex
#
# Usage (from the project folder or from paper/):
#     python paper/make_numbers.py
# Standard library only.

import csv
import json
import math
from decimal import ROUND_FLOOR, ROUND_HALF_UP, Decimal
from fractions import Fraction
from pathlib import Path

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
STUDY = ROOT / "study"
RES = STUDY / "results"

MODELS = [("b32", "laion-b32"), ("l14", "laion-l14"), ("oai", "openai-l14")]
LEVELS = ["L1", "L2", "L3", "L4"]

# Typed: one reader's labels of the original position-1 captions (W: the caption's subject is not
# in the photo; P: the subject is right and a stated detail is wrong), made by looking at each
# photo after the probabilities were known. The split below is computed from these labels and
# results/results.csv.
WRONG_SUBJECT = {
    "animals_img_7", "animals_img_8", "vehicles_img_1", "vehicles_img_4", "vehicles_img_6", "vehicles_img_8",
    "food_img_8", "architecture_img_2", "architecture_img_5", "architecture_img_8", "nature_img_6",
    "technology_img_4", "technology_img_8", "instruments_img_3", "instruments_img_4", "instruments_img_6",
    "clothing_img_3", "clothing_img_5", "clothing_img_6", "clothing_img_9", "space_img_3", "space_img_6",
    "space_img_7", "space_img_8",
}
DETAIL_WRONG = {
    "vehicles_img_0", "vehicles_img_3", "architecture_img_0", "nature_img_0", "nature_img_4", "sports_img_0",
    "sports_img_1", "sports_img_6", "sports_img_7", "sports_img_9", "technology_img_2", "technology_img_9",
    "instruments_img_0", "instruments_img_9", "clothing_img_1", "space_img_9",
}

# Typed: which near miss won each near-arm L4 set that ViT-L/14 (LAION-2B) lost, by its kind of
# change. The winning caption is in the per-draw score files, which the pipeline writes but the
# repository does not keep (study/.gitignore); the margins themselves are in per_photo.csv.
TYPED = {"nl_l14_attr": 8, "nl_l14_phrase": 3}
# The winning near misses the paper quotes (L/14, near arm, from the per-draw scores of the committed run):
#   L4 animals_img_1 "a photo of a tuskless African elephant on dry grassland."
#   L4 technology_img_0 "a photo of a black MacBook on a wooden desk."
#   L4 architecture_img_6 "a photo of the Chicago skyline beside the Pacific Ocean."
#   L4 architecture_img_5 "a photo of the clear Manhattan skyline from above."
#   L3 food_img_1 "a photo of a hamburger without cheese."


def dec(x, n):
    """Round half up after removing float noise."""
    q = Decimal(1).scaleb(-n)
    if isinstance(x, Fraction):
        return str((Decimal(x.numerator) / Decimal(x.denominator)).quantize(q, rounding=ROUND_HALF_UP))
    return str(Decimal(repr(round(float(x), 10))).quantize(q, rounding=ROUND_HALF_UP))


def neg(s):
    return "$-$" + s[1:] if s.startswith("-") else s


def v(x, n):
    """A value with a TeX minus when negative."""
    s = dec(x, n)
    if float(s) == 0:
        s = s.lstrip("-")
    return neg(s)


def sg(x, n):
    """A signed difference: +1.49 or $-$0.03."""
    s = dec(x, n)
    if float(s) == 0:
        return "+" + s.lstrip("-")
    return "+" + s if not s.startswith("-") else neg(s)


def pct(x, n=0):
    return dec(100 * x, n)


def stored(x, n):
    """Round a value a file stored at n + 1 decimals to n, only if that is not a second rounding of a 5."""
    s = str(x)
    assert "." in s and len(s.split(".")[1]) <= n + 1, s
    if len(s.split(".")[1]) == n + 1:
        assert s[-1] != "5", f"{s}: rounding a stored value ending in 5 would round twice"
    return dec(Fraction(s), n)


def rows(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


def wilson(k, n, z=1.959963984540054):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def fisher_two_sided(a, b, c, d):
    """Fisher's exact test for [[a, b], [c, d]]: sum of tables at most as likely as the observed one."""
    r1, c1, n = a + b, a + c, a + b + c + d
    def pr(x):
        return math.comb(c1, x) * math.comb(n - c1, r1 - x) / math.comb(n, r1)
    p0 = pr(a)
    lo, hi = max(0, r1 + c1 - n), min(r1, c1)
    return sum(pr(x) for x in range(lo, hi + 1) if pr(x) <= p0 * (1 + 1e-7))


def sci(p):
    """2.44e-05 -> 2.4 \\times 10^{-5} (math mode)."""
    m, e = f"{p:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def compute():
    N = {}
    cfg = json.load(open(STUDY / "config.json"))
    for k, v_ in TYPED.items():
        N[k] = str(v_)

    # ------------------------------------------------------------ settings (study/config.json)
    N["boot_b"] = f"{cfg['bootstrap']:,}"
    N["seed"] = str(cfg["seed"])
    N["draws"] = str(cfg["draws"])
    N["k_far"] = str(cfg["k"])
    N["k_near"] = str(cfg["near_k"])
    N["tok_tol"] = str(cfg["token_tolerance"])
    N["cal_max"] = str(cfg["calibration_max_accuracy"])
    N["ece_bins"] = str(cfg["ece_bins"])
    N["folds"] = str(cfg["temperature_folds"])
    N["floor"] = dec(Fraction(2, cfg["bootstrap"] + 1), 4)
    N["rev_b32"], N["rev_l14"], N["rev_oai"] = (m["revision"][:7] for m in cfg["models"])

    # ------------------------------------------------------------ photos and captions
    photos = rows(STUDY / "photos.csv")
    N["n_files"] = str(len(photos))
    N["n_distinct"] = str(len({r["sha256"] for r in photos}))
    N["n_study"] = str(sum(r["status"] == "included" for r in photos))
    N["n_dropped_files"] = str(sum(r["status"] == "dropped" for r in photos))
    N["width"] = str({int(r["width"]) for r in photos}.pop())
    assert len({int(r["width"]) for r in photos}) == 1
    N["h_lo"] = str(min(int(r["height"]) for r in photos))
    N["h_hi"] = str(max(int(r["height"]) for r in photos))
    caps = rows(STUDY / "captions.csv")
    assert len(caps) == int(N["n_study"])
    for c in cfg["categories"]:
        N[f"cat_{c}"] = str(sum(r["category"] == c for r in caps))
    N["n_l3"] = str(sum(r["L3"] != "MISSING" for r in caps))
    N["n_l3_missing"] = str(sum(r["L3"] == "MISSING" for r in caps))
    N["n_named"] = str(sum(r["named_l3"] == "yes" for r in caps))
    N["n_l3_unnamed"] = str(int(N["n_l3"]) - int(N["n_named"]))
    l3_by_cat = [sum(r["L3"] != "MISSING" for r in caps if r["category"] == c) for c in cfg["categories"]]
    N["l3_cat_lo"], N["l3_cat_hi"] = str(min(l3_by_cat)), str(max(l3_by_cat))
    N["n_l3_sex"] = str(sum(r["notes"].startswith("L3 is the sex") for r in caps))  # "a male lion", "lionesses"
    # L4 captions that add words both before and after their base noun phrase (the L3 caption, or L2 without one)
    def core(c):
        c = c[len("a photo of "):].rstrip(".")
        for art in ("a ", "an ", "the "):
            if c.startswith(art):
                return c[len(art):]
        return c
    both = 0
    for r in caps:
        base, l4 = core(r["L3"] if r["L3"] != "MISSING" else r["L2"]), core(r["L4"])
        k = l4.find(base)
        both += k > 0 and k + len(base) < len(l4)
    N["l4_both"] = str(both)
    assert 2 * both > len(caps)  # "for most photos, both"
    assert all(r["named_l3"] == "no" for r in caps if r["L3"] == "MISSING")
    frog = next(r for r in caps if r["photo_id"] == cfg["explainer_photo"])
    fp = next(r for r in photos if r["photo_id"] == cfg["explainer_photo"])
    N["frog_photographer"], N["frog_page"] = fp["photographer"], fp["photo_page"]
    assert all(r["photographer"] and r["photo_page"].startswith("https://unsplash.com/photos/") for r in photos)
    for L in LEVELS:
        N[f"frog_{L}"] = frog[L]
    nm = rows(STUDY / "near-misses.csv")
    N["nm_total"] = f"{len(nm):,}".replace(",", "")
    for L in ("L2", "L3", "L4"):
        N[f"nm_{L}"] = str(sum(r["level"] == L for r in nm))
    l4 = [r for r in nm if r["level"] == "L4"]
    N["nm_attr"] = str(sum(r["kind_of_change"] == "changed attribute" for r in l4))
    N["nm_phrase"] = str(sum(r["kind_of_change"] == "changed phrase" for r in l4))
    N["nm_kind"] = str(sum(r["kind_of_change"] == "sibling kind" for r in l4))
    N["nm_number"] = str(sum(r["kind_of_change"] == "changed number" for r in l4))
    assert all(r["kind_of_change"] == "sibling kind" for r in nm if r["level"] in ("L2", "L3"))
    conf = rows(STUDY / "conflicts.csv")
    N["n_conflicts"] = str(len(conf))
    N["n_conflict_photos"] = str(len({r["photo_id"] for r in conf}))

    # ------------------------------------------------------------ candidate sets and lengths
    cs = json.load(open(RES / "candidates/candidates_summary.json"))
    N["n_sets"] = f"{cs['sets']:,}"
    N["n_strings"] = f"{cs['strings']:,}"
    assert cs["fixed_real_set_sizes"] == cs["far_real_set_sizes"] == {"10": 17200}
    assert cs["far5_real_set_sizes"] == {"5": 17200}
    N["n_real_arm"] = f"{cs['fixed_real_set_sizes']['10']:,}"
    N["n_real_near"] = str(cs["near_real_set_sizes"]["5"])
    N["n_null_near"] = f"{sum(cs['near_null_set_sizes'].values()):,}"
    N["n_null_near4"] = str(cs["near_null_set_sizes"]["4"])
    tok = rows(RES / "candidates/tokens.csv")
    t = {(r["level"], r["arm"], r["variant"]): r for r in tok}
    for L in LEVELS:
        N[f"tok_{L}"] = stored(t[(L, "fixed", "plain")]["true_tokens_mean"], 2)
        N[f"fixgap_{L}"] = t[(L, "fixed", "plain")]["max_abs_gap"]
    N["tok_dist_fixed"] = stored(t[("L4", "fixed", "plain")]["distractor_tokens_mean"], 2)
    assert {r["max_abs_gap"] for r in tok if r["arm"] != "fixed"} == {N["tok_tol"]}
    assert {r["max_abs_gap"] for r in tok if r["arm"] == "fixed" and r["variant"] == "padded"} == {"0"}

    # ------------------------------------------------------------ the original run (results.csv)
    R = rows(ROOT / "results/results.csv")
    P = [json.loads(r["Probabilities"]) for r in R]
    stem = [r["Img Filename"][:-4] for r in R]
    N["orig_n"] = str(len(R))
    means = [mean(p[i] for p in P) for i in range(6)]
    sds = [math.sqrt(sum((p[i] - means[i]) ** 2 for p in P) / (len(P) - 1)) for i in range(6)]
    win = [max(range(6), key=lambda i: p[i]) for p in P]
    wins = [win.count(i) for i in range(6)]
    words = [[len(r[f"Prompt {i}"].split()) for i in range(1, 7)] for r in R]
    for i in range(6):
        N[f"o_mean{i + 1}"] = pct(means[i], 2)
        N[f"o_sd{i + 1}"] = pct(sds[i], 2)
        N[f"o_win{i + 1}"] = str(wins[i])
        N[f"o_words{i + 1}"] = dec(Fraction(sum(w[i] for w in words), len(words)), 1)
    lo, hi = wilson(wins[0], len(R))
    N["o_win1_lo"], N["o_win1_hi"] = pct(lo, 1), pct(hi, 1)
    ranks = [1 + sum(q > p[0] for q in p[1:]) for p in P]
    N["o_top3"] = str(sum(r_ <= 3 for r_ in ranks))
    N["o_rank1"] = dec(Fraction(sum(ranks), len(ranks)), 2)
    N["o_p12"] = str(sum(p[0] > p[1] for p in P))
    N["o_p23"] = str(sum(p[1] > p[2] for p in P))
    N["o_ordered"] = str(sum(p[0] > p[1] > p[2] for p in P))
    N["o_true_above"] = str(sum(min(p[:3]) > max(p[3:]) for p in P))
    N["o_p34"] = str(sum(p[2] > p[3] for p in P))
    N["o_won23"] = str(wins[1] + wins[2])
    gaps = sorted((math.log(sorted(p)[-1]) - math.log(sorted(p)[-2])) / 100 for p in P)
    N["o_cosgap"] = dec(gaps[49] / 2 + gaps[50] / 2, 4)
    N["o_longest"] = str(sum(w[0] == max(w) for w in words))
    N["o_longest_strict"] = str(sum(w[0] > max(w[1:]) for w in words))
    xs, ys = [], []
    for w, p in zip(words, P):
        lp = [math.log(x) for x in p]
        xs += [a - mean(w) for a in w]
        ys += [b - mean(lp) for b in lp]
    N["o_len_r"] = dec(sum(a * b for a, b in zip(xs, ys)) / math.sqrt(sum(a * a for a in xs) * sum(b * b for b in ys)), 2)
    cyc = {s: p[0] for s, p in zip(stem, P)}
    N["o_cyc_veh"], N["o_cyc_sport"] = pct(cyc["vehicles_img_9"], 1), pct(cyc["sports_img_4"], 1)
    # caption-fit split (typed labels above), rows of results.csv
    lab = ["W" if s in WRONG_SUBJECT else "P" if s in DETAIL_WRONG else "M" for s in stem]
    for g, key in (("M", "fit"), ("P", "det"), ("W", "wrong")):
        idx = [i for i, l_ in enumerate(lab) if l_ == g]
        N[f"o_{key}_n"] = str(len(idx))
        N[f"o_{key}_wins"] = str(sum(win[i] == 0 for i in idx))
        N[f"o_{key}_p1"] = pct(mean(P[i][0] for i in idx), 1)
        N[f"o_{key}_rank"] = dec(Fraction(sum(ranks[i] for i in idx), len(idx)), 2)
    N["o_wrong_over50"] = str(sum(max(P[i]) > 0.5 for i, l_ in enumerate(lab) if l_ == "W"))
    # position-2 wins, and how many of them are on the wrong-subject rows (where positions 1 to 3 followed the same label)
    N["o_p2_wins"] = str(sum(w_ == 1 for w_ in win))
    N["o_p2_wins_wrong"] = str(sum(win[i] == 1 for i, l_ in enumerate(lab) if l_ == "W"))
    a, b = int(N["o_fit_wins"]), int(N["o_fit_n"]) - int(N["o_fit_wins"])
    c, d = int(N["o_wrong_wins"]), int(N["o_wrong_n"]) - int(N["o_wrong_wins"])
    N["o_fisher"] = sci(fisher_two_sided(a, b, c, d))
    N["o_fisher_txt"] = dec(fisher_two_sided(a, b, c, d), 6)
    N["o_fit_lo"], N["o_fit_hi"] = (pct(x) for x in wilson(a, a + b))
    N["o_wrong_lo"], N["o_wrong_hi"] = (pct(x) for x in wilson(c, c + d))
    # distinct photos: the two duplicate pairs each count once (the cyclists as sports_img_4)
    dup = {r["file"].split("/")[-1][:-4]: r["duplicate_of"].split("/")[-1][:-4] for r in photos if r["duplicate_of"]}
    assert set(dup) | set(dup.values()) == {"sports_img_4", "vehicles_img_9", "technology_img_8", "vehicles_img_1"}
    drop_rows = {"vehicles_img_9", "technology_img_8"}
    keep = [i for i, s in enumerate(stem) if s not in drop_rows]
    fd = [i for i in keep if lab[i] == "M"]
    wd = [i for i in keep if lab[i] == "W"]
    a2, c2 = sum(win[i] == 0 for i in fd), sum(win[i] == 0 for i in wd)
    N["o_fit_n_d"], N["o_wrong_n_d"], N["o_fit_wins_d"], N["o_wrong_wins_d"] = str(len(fd)), str(len(wd)), str(a2), str(c2)
    N["o_fisher_d"] = sci(fisher_two_sided(a2, len(fd) - a2, c2, len(wd) - c2))
    N["o_fisher_d_txt"] = dec(fisher_two_sided(a2, len(fd) - a2, c2, len(wd) - c2), 6)
    N["o_fit_lo_d"], N["o_fit_hi_d"] = (pct(x) for x in wilson(a2, len(fd)))
    N["o_wrong_lo_d"], N["o_wrong_hi_d"] = (pct(x) for x in wilson(c2, len(wd)))
    # logit scale: rescaled means and winners (from the committed table, asserted against the log)
    temp = rows(RES / "tables/temperature_original_log.csv")
    for r in temp:
        s_ = int(r["scale"])
        assert r["winners_same_as_scale_100"] == str(len(R))
        if s_ == 100:
            assert abs(float(r["mean_prob"]) - means[int(r["position"]) - 1]) < 1e-6
        N[f"t{s_}_{r['position']}"] = pct(float(r["mean_prob"]), 1)
    N["t_scales"] = ", ".join(str(s_) for s_ in cfg["temperature_scales"][1:-1]) + ", and " + str(cfg["temperature_scales"][-1])

    # ------------------------------------------------------------ per-photo rows (the unit of analysis)
    pp = rows(RES / "scores/per_photo.csv")
    PP = {}
    for r in pp:
        PP[(r["model"], r["arm"], r["variant"], r["level"], r["photo_id"])] = r

    def col(model, arm, variant, level, metric):
        return {k[4]: float(r[metric]) for k, r in PP.items() if k[:4] == (model, arm, variant, level) and r[metric] != ""}

    LM = {}
    for r in rows(RES / "tables/level_means.csv"):
        LM[(r["subset"], r["model"], r["arm"], r["variant"], r["level"], r["metric"])] = r

    def lmean(model, arm, variant, level, metric):
        """Mean over photos from per_photo.csv, asserted against level_means.csv; with its interval."""
        x = col(model, arm, variant, level, metric)
        m = mean(x.values())
        t_ = LM[("all", model, arm, variant, level, metric)]
        assert int(t_["n"]) == len(x) and close(m, t_["mean"]), (model, arm, level, metric, m, t_["mean"])
        return m, float(t_["lo"]), float(t_["hi"]), len(x)

    CT = {}
    for r in rows(RES / "tables/contrasts.csv"):
        CT[(r["subset"], r["model"], r["arm"], r["variant"], r["contrast"], r["metric"])] = r
    named = {r["photo_id"] for r in caps if r["named_l3"] == "yes"}

    def paired(model, arm, variant, hi_, lo_, metric, subset="all"):
        a_ = col(model, arm, variant, hi_, metric)
        b_ = col(model, arm, variant, lo_, metric)
        ids = sorted(set(a_) & set(b_))
        if subset != "all":
            ids = [i for i in ids if i not in named]
        return {i: a_[i] - b_[i] for i in ids}

    def cmean(model, arm, variant, hi_, lo_, metric, subset="all"):
        d_ = paired(model, arm, variant, hi_, lo_, metric, subset)
        m = mean(d_.values())
        t_ = CT[(subset, model, arm, variant, f"{hi_}-{lo_}", metric)]
        assert int(t_["n"]) == len(d_) and close(m, t_["mean"], 1e-7), (model, arm, variant, hi_, lo_, metric, m, t_["mean"])
        return m, float(t_["lo"]), float(t_["hi"]), len(d_), t_

    def size_int(variant, hi_, lo_, subset="all"):
        a_ = paired("laion-l14", "fixed", variant, hi_, lo_, "logit_margin", subset)
        b_ = paired("laion-b32", "fixed", variant, hi_, lo_, "logit_margin", subset)
        m = mean(a_[i] - b_[i] for i in a_)
        t_ = CT[(subset, "laion-l14 minus laion-b32", "fixed", variant, f"{hi_}-{lo_}", "logit_margin")]
        assert close(m, t_["mean"], 1e-7)
        return m, float(t_["lo"]), float(t_["hi"]), len(a_), t_

    CONTR = [("L2", "L1", "21"), ("L3", "L2", "32"), ("L4", "L3", "43")]

    # 6.1 top-1
    for tag, model in MODELS:
        for arm in ("fixed", "far", "far5"):
            m, lo_, hi_, n_ = lmean(model, arm, "plain", "L1", "top1")
            N[f"top1_{arm}_{tag}_L1"] = dec(m, 3)
            if arm == "fixed":
                N[f"top1_{arm}_{tag}_L1_lo"], N[f"top1_{arm}_{tag}_L1_hi"] = dec(lo_, 3), dec(hi_, 3)
        for L in ("L2", "L3", "L4"):
            for arm in ("fixed", "far", "far5"):
                m = lmean(model, arm, "plain", L, "top1")[0]
                N[f"top1_{arm}_{tag}_{L}"] = dec(m, 3)
            m, lo_, hi_, n_ = lmean(model, "near", "plain", L, "top1")
            N[f"top1_near_{tag}_{L}"], N[f"top1_near_{tag}_{L}_lo"], N[f"top1_near_{tag}_{L}_hi"] = dec(m, 3), dec(lo_, 3), dec(hi_, 3)
            x = col(model, "near", "plain", L, "top1")
            assert all(val in (0.0, 1.0) for val in x.values())
            N[f"near_won_{tag}_{L}"] = str(int(sum(x.values())))
            N[f"near_lost_{tag}_{L}"] = str(int(len(x) - sum(x.values())))
    top1_l1 = [float(N[f"top1_{a}_{t}_L1"]) for a in ("fixed", "far", "far5") for t, _ in MODELS]
    N["top1_l1_lo"], N["top1_l1_hi"] = dec(min(top1_l1), 3), dec(max(top1_l1), 3)
    rest = [lmean(m_, a, "plain", L, "top1")[0] for _, m_ in MODELS for a in ("fixed", "far", "far5") for L in ("L2", "L3", "L4")]
    N["top1_upper_min"] = dec(min(rest), 3)
    # a lower bound must hold for the raw value, so it is rounded down (the minimum is 0.9986)
    N["top1_upper_floor"] = str(Decimal(repr(min(rest))).quantize(Decimal("0.001"), rounding=ROUND_FLOOR))
    assert float(N["top1_upper_floor"]) <= min(rest)
    t1c = [cmean(m_, "fixed", "plain", h, l, "top1")[0] for _, m_ in MODELS for h, l, _ in CONTR]
    N["top1_c_lo"], N["top1_c_hi"] = v(min(t1c), 3), v(max(t1c), 3)

    # 6.2 fixed arm level means
    for tag, model in MODELS:
        for var in ("plain", "padded"):
            for L in LEVELS:
                m, lo_, hi_, n_ = lmean(model, "fixed", var, L, "logit_margin")
                k = f"fx_{var}_{tag}_{L}"
                N[k], N[k + "_lo"], N[k + "_hi"] = dec(m, 2), dec(lo_, 2), dec(hi_, 2)
        for L in LEVELS:
            N[f"fx_true_{tag}_{L}"] = dec(lmean(model, "fixed", "plain", L, "true_logit")[0], 2)
            N[f"fx_dist_{tag}_{L}"] = dec(lmean(model, "fixed", "plain", L, "best_distractor_logit")[0], 2)
        # the best distractor does not change in any paired fixed-arm contrast
        for h, l, _ in CONTR:
            for var in ("plain", "padded"):
                d_ = paired(model, "fixed", var, h, l, "best_distractor_logit")
                assert max(abs(x) for x in d_.values()) < 1e-9
        d41 = paired(model, "fixed", "plain", "L4", "L1", "logit_margin")
        N[f"fx_41_{tag}"] = sg(mean(d41.values()), 2)
        N["n_41"] = str(len(d41))

    # 6.3 the 18-test family
    fam = [r for r in CT.values() if r["primary"] == "True"]
    N["fam_n"] = str(len(fam))
    assert {r["family_size"] for r in fam} == {N["fam_n"]}
    N["fam_excl0"] = str(sum(float(r["lo"]) > 0 or float(r["hi"]) < 0 for r in fam))
    lev = [r for r in fam if r["kind"] == "level"]
    N["fam_levels"] = str(len(lev))
    N["fam_sizes"] = str(sum(r["kind"] == "size interaction" for r in fam))
    assert all(r["p_report"] == "< 0.01 after Holm" for r in lev)
    N["holm_bound"] = "0.01"
    N["holm_floor_adj"] = dec(Fraction(2, cfg["bootstrap"] + 1) * len(fam), 4)
    for tag, model in MODELS:
        for var in ("plain", "padded"):
            for h, l, ck in CONTR:
                m, lo_, hi_, n_, t_ = cmean(model, "fixed", var, h, l, "logit_margin")
                k = f"c{ck}_{var}_{tag}"
                N[k], N[k + "_lo"], N[k + "_hi"] = sg(m, 2), v(lo_, 2), v(hi_, 2)
                N[f"n_c{ck}"] = str(n_)
                if tag != "oai":
                    assert t_["primary"] == "True"
    for var in ("plain", "padded"):
        for h, l, ck in CONTR:
            m, lo_, hi_, n_, t_ = size_int(var, h, l)
            k = f"s{ck}_{var}"
            N[k], N[k + "_lo"], N[k + "_hi"] = sg(m, 2), v(lo_, 2), v(hi_, 2)
            ph = float(t_["p_holm"])
            N[k + "_holm"] = "1" if ph >= 0.9995 else dec(ph, 3)
    plain_size = [abs(float(CT[("all", "laion-l14 minus laion-b32", "fixed", "plain", f"{h}-{l}", "logit_margin")][e]))
                  for h, l, _ in CONTR for e in ("lo", "hi")]
    N["s_plain_bound"] = dec(max(plain_size), 2)

    # 6.4 the filler penalty (padded minus plain true logit, same photos), fixed arm
    pen = {}
    for tag, model in MODELS:
        for L in LEVELS:
            a_ = col(model, "fixed", "padded", L, "true_logit")
            b_ = col(model, "fixed", "plain", L, "true_logit")
            pen[(tag, L)] = mean(a_[i] - b_[i] for i in a_)
            N[f"pen_{tag}_{L}"] = sg(pen[(tag, L)], 2)
        assert abs(pen[(tag, "L4")]) < 1e-9
    # padded size interaction = plain interaction + (L/14's change in filler penalty - B/32's), per contrast
    for h, l, ck in CONTR:
        def pen_change(model):
            a_ = col(model, "fixed", "padded", h, "true_logit")
            b_ = col(model, "fixed", "plain", h, "true_logit")
            c_ = col(model, "fixed", "padded", l, "true_logit")
            d_ = col(model, "fixed", "plain", l, "true_logit")
            ids = sorted(set(a_) & set(c_))
            return mean((a_[i] - b_[i]) - (c_[i] - d_[i]) for i in ids)
        lhs = size_int("padded", h, l)[0]
        rhs = size_int("plain", h, l)[0] + pen_change("laion-l14") - pen_change("laion-b32")
        assert abs(lhs - rhs) < 1e-9
        N[f"penchg_l14_{ck}"] = sg(pen_change("laion-l14"), 2)
        N[f"penchg_b32_{ck}"] = sg(pen_change("laion-b32"), 2)
        N[f"penchg_l14_{ck}_3"] = v(pen_change("laion-l14"), 3)
        N[f"penchg_b32_{ck}_3"] = v(pen_change("laion-b32"), 3)
        N[f"s{ck}_plain_3"] = sg(size_int("plain", h, l)[0], 3)
        N[f"s{ck}_padded_3"] = sg(lhs, 3)
    pl14 = [abs(pen[("l14", L)]) for L in ("L1", "L2", "L3")]
    N["pen_l14_lo"], N["pen_l14_hi"] = dec(min(pl14), 2), dec(max(pl14), 2)

    # 6.5 named L3s
    for tag, model in MODELS:
        for h, l, ck in CONTR[1:]:
            m, lo_, hi_, n_, t_ = cmean(model, "fixed", "plain", h, l, "logit_margin", "without named L3")
            k = f"c{ck}_unnamed_{tag}"
            N[k], N[k + "_lo"], N[k + "_hi"] = sg(m, 2), v(lo_, 2), v(hi_, 2)
            N["n_unnamed_c"] = str(n_)
    for var in ("plain", "padded"):
        for h, l, ck in CONTR[1:]:
            m, lo_, hi_, n_, t_ = size_int(var, h, l, "without named L3")
            k = f"s{ck}_{var}_unnamed"
            N[k], N[k + "_lo"], N[k + "_hi"] = sg(m, 2), v(lo_, 2), v(hi_, 2)
    N["unnamed_share_l14"] = pct(1 - cmean("laion-l14", "fixed", "plain", "L3", "L2", "logit_margin", "without named L3")[0]
                                 / cmean("laion-l14", "fixed", "plain", "L3", "L2", "logit_margin")[0])

    # 6.6 far arm: level-matched distractors
    for tag, model in MODELS:
        for L in LEVELS:
            N[f"far_true_{tag}_{L}"] = dec(lmean(model, "far", "plain", L, "true_logit")[0], 2)
            N[f"far_dist_{tag}_{L}"] = dec(lmean(model, "far", "plain", L, "best_distractor_logit")[0], 2)
            N[f"far_m_{tag}_{L}"] = dec(lmean(model, "far", "plain", L, "logit_margin")[0], 2)
        dm = paired(model, "far", "plain", "L4", "L1", "logit_margin")
        dt = paired(model, "far", "plain", "L4", "L1", "true_logit")
        dd = paired(model, "far", "plain", "L4", "L1", "best_distractor_logit")
        mm, mt, md = mean(dm.values()), mean(dt.values()), mean(dd.values())
        assert abs(mm - (mt - md)) < 1e-9
        N[f"far41_m_{tag}"], N[f"far41_t_{tag}"], N[f"far41_d_{tag}"] = sg(mm, 2), sg(mt, 2), sg(md, 2)
        N[f"far41_share_{tag}"] = pct(-md / mm)
        m43 = cmean(model, "far", "plain", "L4", "L3", "logit_margin")
        t43 = cmean(model, "far", "plain", "L4", "L3", "true_logit")[0]
        d43 = cmean(model, "far", "plain", "L4", "L3", "best_distractor_logit")[0]
        N[f"far43_m_{tag}"], N[f"far43_t_{tag}"], N[f"far43_d_{tag}"] = sg(m43[0], 2), sg(t43, 2), sg(d43, 2)
        N[f"far43_share_{tag}"] = pct(-d43 / m43[0])
        for h, l, ck in CONTR:
            m, lo_, hi_, n_, t_ = cmean(model, "far", "plain", h, l, "logit_margin")
            k = f"farc{ck}_{tag}"
            N[k], N[k + "_lo"], N[k + "_hi"] = sg(m, 2), v(lo_, 2), v(hi_, 2)

    # 6.7 near misses
    AC = {(r["model"], r["level"], r["metric"]): r for r in rows(RES / "tables/arm_comparison.csv")}
    for tag, model in MODELS:
        for L in ("L2", "L3", "L4"):
            m, lo_, hi_, n_ = lmean(model, "near", "plain", L, "logit_margin")
            k = f"nr_m_{tag}_{L}"
            N[k], N[k + "_lo"], N[k + "_hi"] = dec(m, 2), dec(lo_, 2), dec(hi_, 2)
            N[f"nr_true_{tag}_{L}"] = dec(lmean(model, "near", "plain", L, "true_logit")[0], 2)
            N[f"nr_dist_{tag}_{L}"] = dec(lmean(model, "near", "plain", L, "best_distractor_logit")[0], 2)
            N[f"nr_pt_{tag}_{L}"] = dec(lmean(model, "near", "plain", L, "p_true")[0], 3)
            # near minus far5, paired by photo, equal K
            a_ = col(model, "near", "plain", L, "logit_margin")
            b_ = col(model, "far5", "plain", L, "logit_margin")
            d_ = mean(a_[i] - b_[i] for i in a_)
            ac = AC[(model, L, "logit_margin")]
            assert close(d_, ac["mean"], 1e-7)
            for met in ("true_logit",):
                a2_ = col(model, "near", "plain", L, met)
                b2_ = col(model, "far5", "plain", L, met)
                assert max(abs(a2_[i] - b2_[i]) for i in a2_) < 1e-9
            k = f"nf_{tag}_{L}"
            N[k], N[k + "_lo"], N[k + "_hi"] = sg(d_, 2), v(ac["lo"], 2), v(ac["hi"], 2)
        for h, l, ck in CONTR[1:]:
            for met, kk in (("logit_margin", "m"), ("true_logit", "t"), ("best_distractor_logit", "d")):
                m, lo_, hi_, n_, t_ = cmean(model, "near", "plain", h, l, met)
                k = f"nrc{ck}_{kk}_{tag}"
                N[k], N[k + "_lo"], N[k + "_hi"] = sg(m, 2), v(lo_, 2), v(hi_, 2)
    # L/14's L4 losses: the gap by which the winning near miss led, from the margins
    lost = {pid: -x for pid, x in col("laion-l14", "near", "plain", "L4", "logit_margin").items() if x < 0}
    assert len(lost) == int(N["near_lost_l14_L4"]) == TYPED["nl_l14_attr"] + TYPED["nl_l14_phrase"]
    for pid in ("animals_img_1", "technology_img_0", "architecture_img_6", "architecture_img_5"):
        N[f"lossgap_{pid.replace('_img_', '')}"] = dec(lost[pid], 2)

    # 6.8 null sets
    for tag, model in MODELS:
        N[f"null_fx_p_{tag}"] = dec(lmean(model, "fixed", "plain", "L1", "null_top_prob")[0], 2)
        N[f"null_fx_g_{tag}"] = dec(lmean(model, "fixed", "plain", "L1", "null_top_gap")[0], 2)
        for L in ("L2", "L4"):
            assert lmean(model, "fixed", "plain", L, "null_top_prob")[0] == lmean(model, "fixed", "plain", "L1", "null_top_prob")[0]
    for L in LEVELS:
        N[f"null_far_p_l14_{L}"] = dec(lmean("laion-l14", "far", "plain", L, "null_top_prob")[0], 2)
        N[f"null_far_g_l14_{L}"] = dec(lmean("laion-l14", "far", "plain", L, "null_top_gap")[0], 2)
    k5p, k5g, k5m = [], [], []
    for model in ("laion-b32", "laion-l14"):
        for arm, levs in (("far5", LEVELS), ("near", ("L2", "L3", "L4"))):
            for L in levs:
                k5p.append(lmean(model, arm, "plain", L, "null_top_prob")[0])
                k5g.append(lmean(model, arm, "plain", L, "null_top_gap")[0])
                k5m.append(lmean(model, arm, "plain", L, "logit_margin")[0])
    N["k5_p_lo"], N["k5_p_hi"] = dec(min(k5p), 2), dec(max(k5p), 2)
    N["k5_g_lo"], N["k5_g_hi"] = dec(min(k5g), 2), dec(max(k5g), 2)
    N["k5_m_lo"], N["k5_m_hi"] = dec(min(k5m), 2), dec(max(k5m), 2)
    real = [lmean(m_, a, "plain", L, "logit_margin")[0] for m_ in ("laion-b32", "laion-l14")
            for a in ("fixed", "far", "far5") for L in LEVELS]
    N["real_m_lo"], N["real_m_hi"] = dec(min(real), 1), dec(max(real), 1)
    lg = [lmean(m_, a, "plain", L, "null_top_gap")[0] for m_ in ("laion-b32", "laion-l14")
          for a, levs in (("fixed", LEVELS), ("far", LEVELS), ("far5", LEVELS), ("near", ("L2", "L3", "L4"))) for L in levs]
    N["laion_gap_lo"], N["laion_gap_hi"] = dec(min(lg), 1), dec(max(lg), 1)
    nf = [float(AC[(m_, L, "null_top_prob")]["mean"]) for m_ in ("laion-b32", "laion-l14") for L in ("L2", "L3", "L4")]
    N["nf_null_lo"], N["nf_null_hi"] = sg(min(nf), 2), sg(max(nf), 2)
    for tag, model in MODELS:
        N[f"near4_gap_{tag}"] = dec(lmean(model, "near", "plain", "L4", "null_top_gap")[0], 2)

    # 6.9 calibration
    cal = rows(RES / "tables/calibration.csv")
    meas = [r for r in cal if r["measured"] == "True"]
    N["cal_cells"], N["cal_measured"] = str(len(cal)), str(len(meas))
    N["cal_other"] = str(len(cal) - len(meas))
    other = [float(r["accuracy"]) for r in cal if r["measured"] != "True"]
    N["cal_other_lo"] = dec(min(other), 3)
    assert all(float(r["mean_confidence"]) < float(r["accuracy"]) for r in meas)
    assert all(float(r["temperature_mean"]) < 1 for r in meas)
    temps = [float(r["temperature_mean"]) for r in meas]
    N["temp_lo"], N["temp_hi"] = dec(min(temps), 2), dec(max(temps), 2)
    ets = [float(r["ece_ts"]) for r in meas]
    N["ece_ts_lo"], N["ece_ts_hi"] = dec(min(ets), 2), dec(max(ets), 2)
    c_ = next(r for r in meas if r["model"] == "laion-l14" and r["level"] == "L4")
    N["cal_l14_acc"], N["cal_l14_conf"] = dec(float(c_["accuracy"]), 3), dec(float(c_["mean_confidence"]), 3)
    N["cal_l14_brier"], N["cal_l14_brier_ts"] = dec(float(c_["brier"]), 3), dec(float(c_["brier_ts"]), 3)
    N["cal_l14_ece"], N["cal_l14_ece_lo"], N["cal_l14_ece_hi"] = dec(float(c_["ece"]), 3), dec(float(c_["ece_lo"]), 3), dec(float(c_["ece_hi"]), 3)
    c3 = next(r for r in meas if r["model"] == "laion-l14" and r["level"] == "L3")
    N["cal_l14l3_brier"], N["cal_l14l3_brier_ts"] = dec(float(c3["brier"]), 4), dec(float(c3["brier_ts"]), 4)
    c_ = next(r for r in meas if r["model"] == "openai-l14" and r["level"] == "L4")
    for r in meas:
        for e in ("ece", "ece_ts"):
            x, lo_, hi_ = float(r[e]), float(r[e + "_lo"]), float(r[e + "_hi"])
            assert x < (lo_ + hi_) / 2
    assert sum(float(r[e]) < float(r[e + "_lo"]) for r in meas for e in ("ece", "ece_ts")) == 1
    N["cal_oai_ets"], N["cal_oai_ets_lo"] = dec(float(c_["ece_ts"]), 4), dec(float(c_["ece_ts_lo"]), 4)

    # 6.10 prior-corrected cosine
    pc = rows(RES / "scores/prior_corrected.csv")
    PCM = {(r["model"], r["level"]): r for r in rows(RES / "tables/prior_corrected_means.csv")}
    for tag, model in MODELS:
        by = {}
        for r in pc:
            if r["model"] == model:
                by.setdefault(r["level"], {})[r["photo_id"]] = float(r["prior_corrected_cos"])
        for L in LEVELS:
            m = mean(by[L].values())
            t_ = PCM[(model, L)]
            assert close(m, t_["mean"])
            N[f"pc_{tag}_{L}"], N[f"pc_{tag}_{L}_lo"], N[f"pc_{tag}_{L}_hi"] = dec(m, 3), dec(float(t_["lo"]), 3), dec(float(t_["hi"]), 3)
        for h, l, ck in CONTR:
            ids = sorted(set(by[h]) & set(by[l]))
            N[f"pc_up{ck}_{tag}"] = str(sum(by[h][i] > by[l][i] for i in ids))
            N[f"pc_n{ck}"] = str(len(ids))
            N[f"pc_d{ck}_{tag}"] = sg(mean(by[h][i] - by[l][i] for i in ids), 3)
    # logit scale: true_logit / cosine of the same photo and caption (fixed arm, plain, L2)
    for tag, model in MODELS:
        tl = col(model, "fixed", "plain", "L2", "true_logit")
        cosv = {r["photo_id"]: float(r["cos_true"]) for r in pc if r["model"] == model and r["level"] == "L2"}
        sc = [tl[i] / cosv[i] for i in tl]
        assert max(sc) - min(sc) < 1e-4
        N[f"scale_{tag}"] = dec(mean(sc), 1)
    rep = json.load(open(RES / "tables/replication_summary.json"))
    assert abs(float(N["scale_oai"]) - rep["logit_scale"]) < 0.05
    N["scale_round"] = dec(mean(float(N[f"scale_{t}"]) for t, _ in MODELS), 0)

    # 6.11 margins across checkpoints
    ratios = [lmean("openai-l14", "fixed", "plain", L, "logit_margin")[0] / lmean("laion-l14", "fixed", "plain", L, "logit_margin")[0]
              for L in LEVELS]
    N["oai_ratio_lo"], N["oai_ratio_hi"] = pct(min(ratios)), pct(max(ratios))

    # 6.12 the six-position design, rewritten captions
    lps = rows(RES / "scores/ladder_per_photo.csv")
    LS = rows(RES / "scores/ladder_summary.csv")
    for tag, model in MODELS:
        ph = [r for r in lps if r["model"] == model]
        p_ = [[float(r[f"p{i}"]) for i in range(1, 7)] for r in ph]
        w_ = [max(range(6), key=lambda i: q[i]) for q in p_]
        assert [str(w + 1) for w in w_] == [r["winner"] for r in ph]
        N[f"lad_n_{tag}"] = str(len(ph))
        for i in range(6):
            N[f"lad_win{i + 1}_{tag}"] = str(w_.count(i))
        s1 = next(r for r in LS if r["model"] == model and r["position"] == "1")
        assert close(s1["mean_prob"], mean(q[0] for q in p_)) and int(s1["wins"]) == w_.count(0)
        N[f"lad_p1_{tag}"] = dec(mean(q[0] for q in p_), 3)
        N[f"lad_true_above_{tag}"] = str(sum(min(q[:3]) > max(q[3:]) for q in p_))
        N[f"lad_ordered_{tag}"] = str(sum(q[0] > q[1] > q[2] for q in p_))
    lw = [int(N[f"lad_win1_{t}"]) for t, _ in MODELS]
    N["lad_win1_lo"], N["lad_win1_hi"] = str(min(lw)), str(max(lw))
    N["o_p1_mean"] = dec(means[0], 3)

    # ------------------------------------------------------------ replication and run
    N["rep_max"] = sci(rep["max_abs_prob_diff"]).replace("$", "")
    N["rep_max_text"] = dec(rep["max_abs_prob_diff"], 7)
    N["rep_winners"] = str(rep["winners_matching"])
    N["rep_photos"] = str(rep["photos"])
    assert rep["revision"].startswith(N["rev_oai"])
    rl = json.load(open(RES / "run_log.json"))
    N["run_s"] = dec(sum(s_["seconds"] for s_ in rl["stages"]), 0)
    N["run_rep_s"] = dec(next(s_["seconds"] for s_ in rl["stages"] if s_["stage"] == "replicate"), 0)
    env = rl["environment"]
    N["v_python"], N["v_torch"], N["v_tf"], N["v_scipy"], N["v_numpy"] = (env[k] for k in ("python", "torch", "transformers", "scipy", "numpy"))
    return (N,)


# ---------------------------------------------------------------------- tables
def tex_row(cells):
    return " & ".join(cells) + r" \\"


def tables(N):
    T = {}
    lines = [r"\begin{tabular}{@{}l r r r r@{}}", r"\toprule",
             tex_row(["Position", r"Mean $p$ (\%)", r"SD (\%)", "Wins", "Words"]), r"\midrule"]
    for i in range(1, 7):
        lines.append(tex_row([str(i), N[f"o_mean{i}"], N[f"o_sd{i}"], N[f"o_win{i}"], N[f"o_words{i}"]]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_original.tex"] = "\n".join(lines) + "\n"

    lines = [r"\begin{tabular}{@{}l p{3.5cm} r r@{}}", r"\toprule",
             tex_row(["Arm", "False captions", "$K$", "Real sets"]), r"\midrule",
             tex_row(["fixed", f"one L2 caption from each of the other categories; the same nine at every level",
                      N["k_far"], N["n_real_arm"]]),
             tex_row(["far", "one same-level caption from each other category (refilled from another where one is missing)", N["k_far"], N["n_real_arm"]]),
             tex_row(["far5", "as far, four other categories", N["k_near"], N["n_real_arm"]]),
             tex_row(["near", "the photo's four near misses at that level (L2 to L4)", N["k_near"], N["n_real_near"]]),
             r"\bottomrule", r"\end{tabular}"]
    T["table_arms.tex"] = "\n".join(lines) + "\n"

    def ci(k):
        return f"{N[k]} [{N[k + '_lo']}, {N[k + '_hi']}]"
    lines = [r"\begin{tabular}{@{}l l l l@{}}", r"\toprule",
             tex_row(["Model, variant", f"L2$-$L1 ($n={N['n_c21']}$)", f"L3$-$L2 ($n={N['n_c32']}$)", f"L4$-$L3 ($n={N['n_c43']}$)"]),
             r"\midrule"]
    for tag, name in (("l14", "L/14"), ("b32", "B/32")):
        for var in ("plain", "padded"):
            lines.append(tex_row([f"{name}, {var}"] + [ci(f"c{ck}_{var}_{tag}") for ck in ("21", "32", "43")]))
    lines.append(r"\midrule")
    for var in ("plain", "padded"):
        lines.append(tex_row([f"L/14$-$B/32, {var}"] + [ci(f"s{ck}_{var}") for ck in ("21", "32", "43")]))
        lines.append(tex_row(["\\quad Holm $p$"] + [N[f"s{ck}_{var}_holm"] for ck in ("21", "32", "43")]))
    lines.append(r"\midrule")
    for var in ("plain", "padded"):
        lines.append(tex_row([f"OpenAI, {var}$^{{*}}$"] + [ci(f"c{ck}_{var}_oai") for ck in ("21", "32", "43")]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_family.tex"] = "\n".join(lines) + "\n"

    lines = [r"\begin{tabular}{@{}l l r r r@{}}", r"\toprule",
             tex_row(["Model", "Part", "L1", "L4", "L4$-$L1"]), r"\midrule"]
    for tag, name in (("l14", "L/14"), ("b32", "B/32"), ("oai", "OpenAI")):
        lines.append(tex_row([name, "true caption", N[f"far_true_{tag}_L1"], N[f"far_true_{tag}_L4"], N[f"far41_t_{tag}"]]))
        lines.append(tex_row(["", "best distractor", N[f"far_dist_{tag}_L1"], N[f"far_dist_{tag}_L4"], N[f"far41_d_{tag}"]]))
        lines.append(tex_row(["", "margin", N[f"far_m_{tag}_L1"], N[f"far_m_{tag}_L4"], N[f"far41_m_{tag}"]]))
        lines.append(tex_row(["", r"distractor share", "", "", N[f"far41_share_{tag}"] + r"\%"]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_far.tex"] = "\n".join(lines) + "\n"

    lines = [r"\begin{tabular}{@{}l l r r r@{}}", r"\toprule",
             tex_row(["Model", "Measure", "L2", "L3", "L4"]), r"\midrule"]
    for tag, name in (("l14", "L/14"), ("b32", "B/32"), ("oai", "OpenAI")):
        lines.append(tex_row([name, "top-1"] + [N[f"top1_near_{tag}_{L}"] for L in ("L2", "L3", "L4")]))
        lines.append(tex_row(["", "sets lost"] + [N[f"near_lost_{tag}_{L}"] for L in ("L2", "L3", "L4")]))
        lines.append(tex_row(["", "true logit"] + [N[f"nr_true_{tag}_{L}"] for L in ("L2", "L3", "L4")]))
        lines.append(tex_row(["", "best near miss"] + [N[f"nr_dist_{tag}_{L}"] for L in ("L2", "L3", "L4")]))
        lines.append(tex_row(["", "margin"] + [N[f"nr_m_{tag}_{L}"] for L in ("L2", "L3", "L4")]))
        lines.append(tex_row(["", "near$-$far5 margin"] + [N[f"nf_{tag}_{L}"] for L in ("L2", "L3", "L4")]))
        if tag != "oai":
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_near.tex"] = "\n".join(lines) + "\n"

    cal = rows(RES / "tables/calibration.csv")
    name = {"laion-b32": "B/32", "laion-l14": "L/14", "openai-l14": "OpenAI"}
    lines = [r"\begin{tabular}{@{}l l r r r l l r@{}}", r"\toprule",
             tex_row(["Model", "Lv.", "Sets", "Acc.", "Conf.", "ECE [95\\%]", "ECE scaled [95\\%]", r"$T$"]), r"\midrule"]
    for r in cal:
        if r["measured"] != "True":
            continue
        lines.append(tex_row([name[r["model"]], r["level"], r["sets"], dec(float(r["accuracy"]), 3),
                              dec(float(r["mean_confidence"]), 3),
                              f"{dec(float(r['ece']), 3)} [{dec(float(r['ece_lo']), 3)}, {dec(float(r['ece_hi']), 3)}]",
                              f"{dec(float(r['ece_ts']), 3)} [{dec(float(r['ece_ts_lo']), 3)}, {dec(float(r['ece_ts_hi']), 3)}]",
                              dec(float(r["temperature_mean"]), 2)]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_calib.tex"] = "\n".join(lines) + "\n"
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
