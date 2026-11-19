# make_numbers.py
# Writes the numbers, tables, and plot data used by main.tex from the committed result files, so that
# the numbers in the paper are not typed by hand. Exceptions are listed in the paper's "Reproducing
# the results" section: the realized-overlap values in TYPED below, and the settings read from the code.
#
# Inputs (relative to the project folder):
#   hw11_experiments/full_exp_colab/exp_20260314_184951/<doc>/sweep_results_<doc>.csv   the H100 run
#   hw11_experiments/full_exp_local/exp_20260314_131339/<doc>/sweep_results_<doc>.csv   the CPU run
#   hw11_experiments/rerun_20261112/units.csv, original_rows.csv, run_config.json, DONE.json,
#       env/session-*.json, analysis/tables/*.csv                                          the A10 rerun
#   hw11_text_stats/<doc>/stats_data.csv                                                  document statistics
#   hw11_scripts/kamp_hw11_colab.ipynb                                                    the H100 run's log
#
# Every mean, median, SD, count, and correlation is computed from the per-row files (the sweep CSVs,
# units.csv, original_rows.csv) and rounded once. Where the rerun's analysis tables store the same
# value, it is asserted against them. The rerun's Spearman p values are computed here (spearman_p) and
# asserted against analysis/tables/length_trends.csv (SciPy's); the printed p is the table's value,
# except for the post hoc top_k 1 to 10 test, which the table does not hold.
#
# Outputs (in paper/): numbers.tex, table_docs.tex, table_size.tex, table_overlap.tex,
# table_stops.tex, table_time.tex, plot_rank.tex, plot_rerun.tex, plot_time.tex
#
# Usage (from the project folder or from paper/):
#     python paper/make_numbers.py
# Standard library only.

import csv
import json
import math
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from statistics import median, stdev

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
EXP = ROOT / "hw11_experiments"
RUNS = {"gpu": EXP / "full_exp_colab/exp_20260314_184951", "cpu": EXP / "full_exp_local/exp_20260314_131339"}
RERUN = EXP / "rerun_20261112"
# The third document's folder and file names carry the downloader's label, which is wrong: the paper is
# Egan and Heim's know-your-customer proposal (arXiv 2310.13625), not a text on the AI Act.
DOCS = [("act", "The-AI-Act"), ("cou", "AIA-Trilogue-Coreper"), ("kyc", "Foundation_Models_EU_AI_Act_arxiv_2310.13625")]
NAME = {"act": "2021 proposal", "cou": "Council text", "kyc": "KYC paper"}
KS = [1, 2, 3, 5, 7, 10, 15, 20]
SIZES = [200, 300, 500, 750, 1000, 1500]
OVERLAPS = [0, 50, 100, 150, 200]
BUDGETS = [50, 100, 200, 300, 500]
BASE = {"top_k": 2, "chunk_size": 500, "chunk_overlap": 100, "max_new_tokens": 300}

# Typed: realized overlap at chunk size 500, the mean number of characters a chunk shares with the next
# one on the same page (longest suffix equal to the next chunk's prefix), and the share of boundaries
# with none at nominal overlap 50. Measured from the three PDFs with the study's loader and splitter by
# a check that is not in this repository (two of the PDFs are not in it either); the 2021 proposal's
# values can be rebuilt from hw11_texts/The-AI-Act.pdf.
TYPED = {
    "ro_act_0": "0", "ro_act_50": "4", "ro_act_100": "76", "ro_act_150": "96", "ro_act_200": "165",
    "ro_cou_0": "0", "ro_cou_50": "11", "ro_cou_100": "75", "ro_cou_150": "107", "ro_cou_200": "171",
    "ro_kyc_0": "0", "ro_kyc_50": "3", "ro_kyc_100": "68", "ro_kyc_150": "103", "ro_kyc_200": "162",
    "ro_none50_act": "82", "ro_none50_cou": "48", "ro_none50_kyc": "89",
}


def dec(x, n):
    """Round half up after removing float noise."""
    q = Decimal(1).scaleb(-n)
    return str(Decimal(repr(round(float(x), 10))).quantize(q, rounding=ROUND_HALF_UP))


def neg(s):
    return "$-$" + s[1:] if s.startswith("-") else s


def sg(x, n):
    """A signed difference: +0.019 or $-$0.002."""
    s = dec(x, n)
    if float(s) == 0:
        return "+" + s.lstrip("-")
    return "+" + s if not s.startswith("-") else neg(s)


def comma(n):
    return f"{int(n):,}"


def rows(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


def ranks(xs):
    """Average ranks (1-based), ties sharing their mean rank."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for t in range(i, j + 1):
            r[order[t]] = (i + j) / 2 + 1
        i = j + 1
    return r


def pearson(x, y):
    mx, my = mean(x), mean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy)


def spearman(x, y):
    return pearson(ranks(x), ranks(y))


def _betacf(a, b, x):
    """Continued fraction for the regularized incomplete beta function (Lentz's method)."""
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((a - 1.0 + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (a + b + m) * x / ((a + m2) * (a + 1.0 + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def betainc(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lb) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lb) * _betacf(b, a, 1.0 - x) / b


def spearman_p(rho, n):
    """Two-sided p for Spearman's rho by the t approximation (as SciPy computes it)."""
    df = n - 2
    t2 = rho * rho * df / (1.0 - rho * rho)
    return betainc(df / 2.0, 0.5, df / (df + t2))


def ols(X, y):
    """Least squares with an intercept: returns coefficients [b0, b1, ...] and R squared."""
    A = [[1.0] + list(r) for r in X]
    p = len(A[0])
    M = [[sum(a[i] * a[j] for a in A) for j in range(p)] + [sum(a[i] * t for a, t in zip(A, y))] for i in range(p)]
    for c in range(p):
        piv = max(range(c, p), key=lambda r: abs(M[r][c]))
        M[c], M[piv] = M[piv], M[c]
        for r in range(p):
            if r != c:
                f = M[r][c] / M[c][c]
                M[r] = [a - f * b for a, b in zip(M[r], M[c])]
    b = [M[i][p] / M[i][i] for i in range(p)]
    fit = [sum(bi * ai for bi, ai in zip(b, a)) for a in A]
    my = mean(y)
    r2 = 1 - sum((t - f) ** 2 for t, f in zip(y, fit)) / sum((t - my) ** 2 for t in y)
    return b, r2


def sweep(run, doc):
    return rows(RUNS[run] / doc / f"sweep_results_{doc}.csv")


def compute():
    N = dict(TYPED)
    S = {(run, tag): sweep(run, doc) for run in RUNS for tag, doc in DOCS}
    queries = [r["query"] for r in S[("gpu", "act")] if r["sweep_param"] == "top_k" and r["top_k"] == "1"]
    assert len(queries) == 3
    for (run, tag), rs in S.items():
        assert len(rs) == 72
        # each sweep varies only its own setting
        for r in rs:
            for p, v in BASE.items():
                if p != r["sweep_param"]:
                    assert int(r[p]) == v, (run, tag, r)

    # ------------------------------------------------------------ documents
    for tag, doc in DOCS:
        st = rows(ROOT / "hw11_text_stats" / doc / "stats_data.csv")[0]
        N[f"pages_{tag}"] = comma(st["total_pages"])
        N[f"words_{tag}"] = comma(st["total_words"])
        N[f"chars_{tag}"] = comma(st["total_characters"])
        N[f"chunks_{tag}"] = comma(st["total_chunks"])
        base_n = {int(r["num_total_chunks"]) for r in S[("gpu", tag)] if r["sweep_param"] == "top_k"}
        assert base_n == {int(st["total_chunks"])}
    N["n_runs_doc"] = str(len(S[("gpu", "act")]))
    N["n_runs_hw"] = str(sum(len(S[("gpu", t)]) for t, _ in DOCS))
    N["n_runs_all"] = str(sum(len(v) for v in S.values()))
    N["n_settings_q"] = str(len(KS) + len(SIZES) + len(OVERLAPS) + len(BUDGETS))
    # pipelines built per document and run (kamp_hw11.py's baseline step, the top_k sweep's, one per chunk size,
    # and one per overlap; experiment_runner.py), and the baseline step's extra answers (not in the CSVs)
    N["n_embed"] = str(1 + 1 + len(SIZES) + len(OVERLAPS))
    N["n_extra"] = str(len(DOCS) * len(queries))
    N["n_base_reps"] = str(sum(1 for r in S[("gpu", "act")] if r["query"] == queries[0]
                               and all(int(r[p]) == v for p, v in BASE.items())))

    # ------------------------------------------------------------ retrieval: rank and top_k (H100 run)
    def sel(run, tag, param, **kw):
        return [r for r in S[(run, tag)] if r["sweep_param"] == param and all(int(r[k]) == v for k, v in kw.items())]

    plot_rank = {}
    top1_flat, q2_top = 0, 0
    for tag, _ in DOCS:
        mk, kth = {}, {}
        for k in KS:
            rs = sel("gpu", tag, "top_k", top_k=k)
            assert len(rs) == 3
            mk[k] = mean(float(r["mean_similarity"]) for r in rs)
            kth[k] = mean(float(r["min_similarity"]) for r in rs)
            N[f"mk_{tag}_{k}"] = dec(mk[k], 4)
            N[f"kth_{tag}_{k}"] = dec(kth[k], 4)
            N[f"mk3_{tag}_{k}"] = dec(mk[k], 3)
            N[f"kth3_{tag}_{k}"] = dec(kth[k], 3)
        plot_rank[tag] = (mk, kth)
        N[f"drop_{tag}"] = dec(mk[1] - mk[20], 3)
        N[f"droppct_{tag}"] = dec(100 * (mk[1] - mk[20]) / mk[1], 1)
        for q in queries:
            tops = [float(r["max_similarity"]) for r in sel("gpu", tag, "top_k") if r["query"] == q]
            top1_flat += max(tops) - min(tops) == 0
            means = [float(r["mean_similarity"]) for r in sel("gpu", tag, "top_k") if r["query"] == q]
            assert all(a >= b for a, b in zip(means, means[1:]))      # the mean of the top k never rises
        for k in KS:
            by_q = {r["query"]: float(r["mean_similarity"]) for r in sel("gpu", tag, "top_k", top_k=k)}
            q2_top += max(by_q, key=by_q.get) == queries[1]
    N["top1_flat"] = str(top1_flat)
    N["n_doc_q"] = str(len(DOCS) * len(queries))
    N["q2_top"] = str(q2_top)
    N["q2_cells"] = str(len(DOCS) * len(KS))
    # most of the drop in the first five ranks
    for t, _ in DOCS:
        N[f"drop5share_{t}"] = dec(100 * (plot_rank[t][0][1] - plot_rank[t][0][5]) / (plot_rank[t][0][1] - plot_rank[t][0][20]), 0)
    late = max(plot_rank[t][0][a] - plot_rank[t][0][b] for t, _ in DOCS for a, b in zip(KS[3:], KS[4:]))
    N["late_step_max"] = dec(late, 3)

    # baseline per query (the top_k sweep's k = 2 rows; the other sweeps repeat the same scores)
    for tag, _ in DOCS:
        rs = sel("gpu", tag, "top_k", top_k=2)
        for i, q in enumerate(queries, 1):
            N[f"base_{tag}_q{i}"] = dec(next(float(r["mean_similarity"]) for r in rs if r["query"] == q), 4)
        N[f"base_{tag}"] = dec(mean(float(r["mean_similarity"]) for r in rs), 4)
        N[f"base3_{tag}"] = dec(mean(float(r["mean_similarity"]) for r in rs), 3)
        N[f"best_{tag}"] = dec(max(float(r["max_similarity"]) for r in rs), 3)
        # the baseline rows of the four sweeps give the same scores
        allb = [r for r in S[("gpu", tag)] if all(int(r[p]) == v for p, v in BASE.items())]
        assert len(allb) == 12
        for q in queries:
            assert len({r["mean_similarity"] for r in allb if r["query"] == q}) == 1
    kyc_low = all(float(a["mean_similarity"]) < min(float(b["mean_similarity"]), float(c["mean_similarity"]))
                  for a, b, c in zip(S[("gpu", "kyc")], S[("gpu", "act")], S[("gpu", "cou")]))
    assert kyc_low                                          # lowest on every row, setting for setting

    # ------------------------------------------------------------ chunk size
    hi200, lo1500, lo750 = 0, 0, 0
    for tag, _ in DOCS:
        for c in SIZES:
            rs = sel("gpu", tag, "chunk_size", chunk_size=c)
            N[f"sz_{tag}_{c}"] = dec(mean(float(r["mean_similarity"]) for r in rs), 4)
            N[f"sz3_{tag}_{c}"] = dec(mean(float(r["mean_similarity"]) for r in rs), 3)
            N[f"szt1_{tag}_{c}"] = dec(mean(float(r["max_similarity"]) for r in rs), 3)
            n = {int(r["num_total_chunks"]) for r in rs}
            assert len(n) == 1
            N[f"nc_{tag}_{c}"] = comma(n.pop())
            N[f"ctx_{tag}_{c}"] = comma(round(mean(int(r["context_length_chars"]) for r in rs)))
        N[f"szrange_{tag}"] = dec(mean(float(r["mean_similarity"]) for r in sel("gpu", tag, "chunk_size", chunk_size=200))
                                  - mean(float(r["mean_similarity"]) for r in sel("gpu", tag, "chunk_size", chunk_size=1500)), 3)
        N[f"ncratio_{tag}"] = dec(int(N[f"nc_{tag}_200"].replace(",", "")) / int(N[f"nc_{tag}_1500"].replace(",", "")), 1)
        for q in queries:
            v = {int(r["chunk_size"]): float(r["mean_similarity"]) for r in sel("gpu", tag, "chunk_size") if r["query"] == q}
            hi200 += max(v, key=v.get) == 200
            lo1500 += min(v, key=v.get) == 1500
            lo750 += min(v, key=v.get) == 750
    N["sz_hi200"], N["sz_lo1500"], N["sz_lo750"] = str(hi200), str(lo1500), str(lo750)
    assert lo1500 + lo750 == len(DOCS) * len(queries)
    N["size_ratio"] = dec(1500 / 200, 1)
    N["ovshare_200"], N["ovshare_1500"] = dec(100 * BASE["chunk_overlap"] / 200, 0), dec(100 * BASE["chunk_overlap"] / 1500, 0)
    sz = {t: {c: float(N[f"sz_{t}_{c}"]) for c in SIZES} for t, _ in DOCS}
    assert sz["act"][300] < sz["act"][500] and sz["cou"][300] < sz["cou"][500] and sz["kyc"][300] > sz["kyc"][500]
    assert sz["cou"][1000] > sz["cou"][750] and sz["kyc"][1000] > sz["kyc"][750] and sz["act"][1000] < sz["act"][750]
    # the KYC paper's most frequent words (its committed text-statistics report)
    rep = (ROOT / "hw11_text_stats" / DOCS[2][1] / "stats_report.md").read_text()
    top = re.findall(r"^\| (\d+) \| ([a-z']+) \| (\d+) \|$", rep.split("## Word Frequency (Top 30, Excluding Stop Words)")[1].split("##")[0], re.M)
    assert len(top) == 30 and "foundation" not in [w for _, w, _ in top]
    for i in range(4):
        N[f"kyc_w{i + 1}"], N[f"kyc_c{i + 1}"] = top[i][1].upper() if top[i][1] in ("ai", "kyc") else top[i][1], top[i][2]

    # ------------------------------------------------------------ overlap
    below0, cells = 0, 0
    moves = []
    for tag, _ in DOCS:
        m = {}
        for o in OVERLAPS:
            rs = sel("gpu", tag, "chunk_overlap", chunk_overlap=o)
            m[o] = mean(float(r["mean_similarity"]) for r in rs)
            N[f"ov_{tag}_{o}"] = dec(m[o], 4)
            n = {int(r["num_total_chunks"]) for r in rs}
            assert len(n) == 1
            N[f"novc_{tag}_{o}"] = comma(n.pop())
            if o:
                N[f"ovd_{tag}_{o}"] = sg(m[o] - m[0], 3)
        moves.append(max(m.values()) - min(m.values()))
        N[f"ovmove_{tag}"] = dec(max(m.values()) - min(m.values()), 3)
        # the text says overlap moves each document's mean less than chunk size does (query means)
        szm = [mean(float(r["mean_similarity"]) for r in sel("gpu", tag, "chunk_size", chunk_size=c)) for c in SIZES]
        assert max(m.values()) - min(m.values()) < max(szm) - min(szm)
        # and szrange (200 minus 1,500 characters) is that document's whole chunk-size span
        assert max(szm) == szm[SIZES.index(200)] and min(szm) == szm[SIZES.index(1500)]
        for q in queries:
            v = {int(r["chunk_overlap"]): float(r["mean_similarity"]) for r in sel("gpu", tag, "chunk_overlap") if r["query"] == q}
            for o in OVERLAPS[1:]:
                cells += 1
                below0 += v[o] < v[0]
        assert m[100] > m[0] and m[150] < m[100]
    N["ov_below0"], N["ov_cells"] = str(below0), str(cells)
    N["ovmove_max"] = dec(max(moves), 3)
    assert max(moves) == moves[2]                            # the KYC paper moves most

    # ------------------------------------------------------------ H100 against CPU on retrieval
    diff = 0.0
    for tag, _ in DOCS:
        for a, b in zip(S[("gpu", tag)], S[("cpu", tag)]):
            assert all(a[c] == b[c] for c in ("query", "top_k", "chunk_size", "chunk_overlap", "max_new_tokens",
                                               "num_total_chunks", "context_length_chars"))
            diff = max(diff, *(abs(float(a[c]) - float(b[c])) for c in ("mean_similarity", "max_similarity", "min_similarity")))
    N["gpu_cpu_score_diff"] = f"{diff:.1e}".replace("e-07", r"\times10^{-7}")
    assert diff < 1e-6

    # ------------------------------------------------------------ March answers: blanked text, budget, window
    blank = {(run, tag): sum(r["answer"].strip() == "" for r in S[(run, tag)]) for run in RUNS for tag, _ in DOCS}
    N["blank_cou"] = str(blank[("gpu", "cou")] + blank[("cpu", "cou")])
    N["blank_act"] = str(blank[("gpu", "act")] + blank[("cpu", "act")])
    N["blank_all"] = str(sum(blank.values()))
    assert blank[("gpu", "kyc")] == blank[("cpu", "kyc")] == 0
    assert all(int(r["answer_length_words"]) > 0 for v in S.values() for r in v)

    O = rows(RERUN / "original_rows.csv")
    assert len(O) == 432
    Oi = {(r["run"], r["doc_label"], int(r["row"])): r for r in O}
    runname = {"gpu": "colab", "cpu": "local"}
    for run in RUNS:
        for tag, doc in DOCS:
            for i, r in enumerate(S[(run, tag)], 1):
                o = Oi[(runname[run], doc, i)]
                assert all(o[c] == r[c] for c in ("query", "top_k", "chunk_size", "chunk_overlap", "max_new_tokens",
                                                   "context_length_chars", "answer_length_words"))
                r["_tokens"] = int(o["answer_tokens"])
                r["_prompt"] = int(o["prompt_tokens"])
                r["_at_budget"] = o["answer_at_budget"] == "True"
                r["_over"] = o["sequence_over_window"] == "True"
                r["_seq"] = int(o["sequence_tokens"])
                r["_prompt_over"] = o["prompt_over_window"] == "True"
    N["ret_rows_equal"] = str(sum(r["context_chars_equal"] == "True" and r["chunk_count_equal"] == "True" for r in O))
    N["n_orig_rows"] = str(len(O))
    N["ret_score_diff"] = f"{max(float(r['score_abs_diff']) for r in O):.1e}".replace("e-07", r"\times10^{-7}")
    assert max(float(r["score_abs_diff"]) for r in O) < 1e-6         # the chapter's "scores within a millionth"
    N["window"] = comma(rows(RERUN / "units.csv")[0]["window"])

    allrows = [(run, tag, r) for (run, tag), v in S.items() for r in v]
    for run in RUNS:
        for b in BUDGETS:
            rs = [r for rr, t, r in allrows if rr == run and int(r["max_new_tokens"]) == b]
            N[f"mb_{run}_{b}"] = str(sum(r["_at_budget"] for r in rs))
            N[f"mbn_{run}_{b}"] = str(len(rs))
    rs300 = [r for _, _, r in allrows if int(r["max_new_tokens"]) == 300]
    N["mb300_all"] = str(sum(r["_at_budget"] for r in rs300))
    N["mb300_n"] = str(len(rs300))
    N["mb300_pct"] = dec(100 * sum(r["_at_budget"] for r in rs300) / len(rs300), 0)
    gpu300 = [r for rr, _, r in allrows if rr == "gpu" and int(r["max_new_tokens"]) == 300]
    N["mb300_gpu_pct"] = dec(100 * sum(r["_at_budget"] for r in gpu300) / len(gpu300), 0)

    k20 = [(run, tag, r) for run, tag, r in allrows if int(r["top_k"]) == 20]
    N["k20_rows"] = str(len(k20))
    N["k20_over"] = str(sum(r["_over"] for _, _, r in k20))
    N["k20_over_gpu"] = str(sum(r["_over"] for run, _, r in k20 if run == "gpu"))
    N["k20_over_cpu"] = str(sum(r["_over"] for run, _, r in k20 if run == "cpu"))
    N["over_all"] = str(sum(r["_over"] for _, _, r in allrows))
    assert N["over_all"] == N["k20_over"]
    under = [(run, tag, r) for run, tag, r in k20 if not r["_over"]]
    assert len(under) == 1
    run_u, tag_u, ru = under[0]
    assert (run_u, tag_u, ru["query"]) == ("cpu", "act", queries[1])
    N["under_seq"], N["under_prompt"], N["under_ans"] = comma(ru["_seq"]), comma(ru["_prompt"]), str(ru["_tokens"])
    assert ru["_seq"] == ru["_prompt"] + ru["_tokens"] + 1           # plus the end token
    for tag, _ in DOCS:
        for i, q in enumerate(queries, 1):
            p = {r["_prompt"] for run, t, r in k20 if t == tag and r["query"] == q}
            assert len(p) == 1
            N[f"p20_{tag}_q{i}"] = comma(p.pop())
    p20 = [r["_prompt"] for _, _, r in k20]
    N["p20_lo"], N["p20_hi"] = comma(min(p20)), comma(max(p20))
    po = [(run, tag, r) for run, tag, r in allrows if r["_prompt_over"]]
    N["prompt_over_rows"] = str(len(po))
    N["prompt_over_settings"] = str(len({(tag, r["query"], r["top_k"]) for _, tag, r in po}))
    assert {tag for _, tag, _ in po} == {"cou"} and {int(r["top_k"]) for _, _, r in po} == {20}
    k15 = [r for _, _, r in allrows if int(r["top_k"]) == 15]
    N["k15_seq_max"] = comma(max(r["_seq"] for r in k15))
    for k in (15, 10):
        p = [r["_prompt"] for _, _, r in allrows if int(r["top_k"]) == k]
        N[f"p{k}_lo"], N[f"p{k}_hi"] = comma(min(p)), comma(max(p))
    N["prompt_bare_lo"] = str(min(r["_prompt"] for _, _, r in allrows if int(r["top_k"]) == 1))

    # March answer-length noise at the baseline: 18 cells (3 documents, 3 queries, 2 runs) of 4 identical runs
    sds, rngs, capped, n_base = [], [], 0, 0
    cap_w, own_w = [], []
    for (run, tag), v in S.items():
        for q in queries:
            cell = [r for r in v if r["query"] == q and all(int(r[p]) == x for p, x in BASE.items())]
            assert len(cell) == 4
            w = [int(r["answer_length_words"]) for r in cell]
            sds.append(stdev(w))
            rngs.append(max(w) - min(w))
            for r in cell:
                n_base += 1
                (cap_w if r["_at_budget"] else own_w).append(int(r["answer_length_words"]))
    N["mn_cells"], N["mn_answers"] = str(len(sds)), str(n_base)
    N["mn_sd"] = dec(mean(sds), 0)
    N["mn_range"] = dec(mean(rngs), 0)
    N["mn_range_max"] = str(max(rngs))
    N["mn_capped"] = str(len(cap_w))
    N["mn_capped_words"] = dec(mean(cap_w), 0)
    N["mn_own_words_lo"], N["mn_own_words_hi"] = str(min(own_w)), str(max(own_w))
    N["mn_own"] = str(len(own_w))
    N["tok_per_word"] = dec(sum(r["_tokens"] for _, _, r in allrows) / sum(int(r["answer_length_words"]) for _, _, r in allrows), 2)
    N["mean_words_300"] = dec(mean(int(r["answer_length_words"]) for r in rs300), 0)

    # ------------------------------------------------------------ the A10 rerun
    U = rows(RERUN / "units.csv")
    cfg = json.load(open(RERUN / "run_config.json"))
    done = json.load(open(RERUN / "DONE.json"))
    env = json.load(open(sorted((RERUN / "env").glob("session-*.json"))[-1]))
    cap = cfg["answer_cap"]
    N["n_units"] = comma(len(U))
    N["seeds"] = str(cfg["seeds"])
    N["cap"] = str(cap)
    N["n_rr_settings"] = str(len(cfg["settings"]))
    N["rr_gpu"] = env["gpu"]["name"].replace("NVIDIA ", "")
    N["rr_temp"] = str(cfg["decoding"]["temperature"])
    N["rr_topk"] = str(cfg["decoding"]["top_k"])
    N["rr_topp"] = str(cfg["decoding"]["top_p"])
    assert cfg["decoding"]["do_sample"] is True and cfg["dtype"] == "bfloat16"
    N["v_torch_rr"] = env["versions"]["torch"].split("+")[0]
    N["v_tf_rr"] = env["versions"]["transformers"]
    # the CPU run's transformers version (requirements.txt pins the CPU run's environment)
    req = dict(l.split("==") for l in (ROOT / "requirements.txt").read_text().split() if "==" in l)
    N["v_tf_cpu"] = req["transformers"]
    N["v_st_rr"] = env["versions"]["sentence-transformers"]
    N["v_py_rr"] = env["versions"]["python"]
    N["rev_gen"] = env["models"]["generator"]["revision"][:7]
    N["rev_emb"] = env["models"]["embedder"]["revision"][:7]
    N["rr_commit"] = env["git"]["commit"][:7]
    assert not env["git"]["dirty"] and done["units"] == len(U)
    for u in U:
        for c in ("answer_tokens", "generated_tokens", "answer_budget", "prompt_tokens", "k_used", "chunks_dropped",
                  "top_k", "chunk_size", "chunk_overlap", "answer_length_words", "seed_index", "query_index"):
            u[c] = int(u[c])
        for c in ("generation_time_sec", "retrieval_time_sec"):
            u[c] = float(u[c])
        assert u["prompt_tokens"] + u["generated_tokens"] <= int(u["window"])

    # stop reasons by budget, asserted against the analysis table
    st = {int(float(r["answer_budget"])): r for r in rows(RERUN / "analysis/tables/stop_reasons.csv")}
    for b in BUDGETS + [cap]:
        g = [u for u in U if u["answer_budget"] == b]
        eos = sum(u["stop_reason"] == "eos" for u in g)
        cp = sum(u["stop_reason"] == "cap" for u in g)
        assert eos + cp == len(g)
        med = median(u["answer_tokens"] for u in g)
        medw = median(u["answer_length_words"] for u in g)
        assert int(st[b]["n"]) == len(g) and int(st[b]["eos"]) == eos and int(st[b]["cap"]) == cp
        assert close(st[b]["median_tokens"], med) and close(st[b]["median_words"], medw)
        N[f"rs_n_{b}"], N[f"rs_eos_{b}"], N[f"rs_cap_{b}"] = comma(len(g)), str(eos), str(cp)
        N[f"rs_med_{b}"], N[f"rs_medw_{b}"] = dec(med, 0), dec(medw, 0)
    g = [u for u in U if u["answer_budget"] == cap]
    N["rs_eos_pct"] = dec(100 * int(N[f"rs_eos_{cap}"]) / len(g), 0)
    eos768 = [u["answer_tokens"] for u in g if u["stop_reason"] == "eos"]
    N["rs_eos_med"] = dec(median(eos768), 0)
    N["rs_eos_lo"], N["rs_eos_hi"] = str(min(eos768)), str(max(eos768))
    N["rs_over300_pct"] = dec(100 * sum(u["answer_tokens"] > 300 for u in g) / len(g), 0)
    N["rs_over500_pct"] = dec(100 * sum(u["answer_tokens"] > 500 for u in g) / len(g), 0)
    N["rr_tok_per_word"] = dec(sum(u["answer_tokens"] for u in U) / sum(u["answer_length_words"] for u in U), 2)

    # packing
    tk = [u for u in U if u["sweep_param"] == "top_k"]
    N["pk_dropped"] = str(sum(u["chunks_dropped"] > 0 for u in U))
    assert all(u["chunks_dropped"] == 0 for u in U if u["sweep_param"] != "top_k")
    assert all(u["chunks_dropped"] == 0 for u in tk if u["top_k"] <= 10)
    kept = [u["k_used"] for u in tk if u["top_k"] in (15, 20)]
    N["pk_lo"], N["pk_hi"] = str(min(kept)), str(max(kept))
    N["pk_mean"] = dec(mean(kept), 1)
    # top_k 15 and 20 give the generator the same packed prompt (same chunks, tokens, and context) for every document,
    # query, and seed index, so those two settings differ only in their seeds
    p15 = {(u["doc_label"], u["query_index"], u["seed_index"]): (u["k_used"], u["prompt_tokens"], u["context_length_chars_used"])
           for u in tk if u["top_k"] == 15}
    p20 = {(u["doc_label"], u["query_index"], u["seed_index"]): (u["k_used"], u["prompt_tokens"], u["context_length_chars_used"])
           for u in tk if u["top_k"] == 20}
    assert p15 == p20 and len(p15) == 27
    N["pk_prompt_max"] = comma(max(u["prompt_tokens"] for u in U))
    N["pk_limit"] = comma(int(U[0]["window"]) - cap)

    # retrieval reproduces March: the rerun's seed-0 top_k 2 scores equal the March baseline scores
    for tag, doc in DOCS:
        for i, q in enumerate(queries, 1):
            u = next(u for u in U if u["doc_label"] == doc and u["sweep_param"] == "top_k" and u["top_k"] == 2
                     and u["query_index"] == i and u["seed_index"] == 0)
            assert abs(float(u["mean_similarity"]) - float(N[f"base_{tag}_q{i}"])) < 6e-5

    # answer length against the settings (budget 768, all seeds), rho asserted against the analysis table
    lt = {r["setting"]: r for r in rows(RERUN / "analysis/tables/length_trends.csv")}
    for p, key in (("top_k", "k"), ("chunk_size", "size"), ("chunk_overlap", "ov")):
        gg = [u for u in U if u["sweep_param"] == p]
        rho = spearman([u[p] for u in gg], [u["answer_tokens"] for u in gg])
        e = [u for u in gg if u["stop_reason"] == "eos"]
        rho_e = spearman([u[p] for u in e], [u["answer_tokens"] for u in e])
        assert close(rho, lt[p]["rho"], 1e-9) and close(rho_e, lt[p]["rho_eos"], 1e-9)
        assert close(spearman_p(rho, len(gg)), lt[p]["p"], 1e-7) and close(spearman_p(rho_e, len(e)), lt[p]["p_eos"], 1e-7)
        assert int(lt[p]["n"]) == len(gg) and int(lt[p]["n_eos"]) == len(e)
        N[f"rho_{key}"], N[f"rho_{key}_p"], N[f"rho_{key}_n"] = sg(rho, 2), dec(float(lt[p]["p"]), 2), str(len(gg))
        N[f"rhoe_{key}"], N[f"rhoe_{key}_p"], N[f"rhoe_{key}_n"] = sg(rho_e, 2), dec(float(lt[p]["p_eos"]), 2), str(len(e))
    N["rho_p_min"] = dec(min(float(lt[p]["p"]) for p in lt), 2)
    # as a bound that holds for the raw value ("p above"): rounded down
    N["rho_p_floor"] = str(Decimal(repr(min(float(lt[p]["p"]) for p in lt))).quantize(Decimal("0.01"), rounding="ROUND_FLOOR"))
    # post hoc: top_k 1 to 10 only (no chunk dropped)
    gg = [u for u in tk if u["top_k"] <= 10]
    r10 = spearman([u["top_k"] for u in gg], [u["answer_tokens"] for u in gg])
    N["rho_k10"], N["rho_k10_n"], N["rho_k10_p"] = sg(r10, 2), str(len(gg)), dec(spearman_p(r10, len(gg)), 2)
    for k in KS:
        N[f"rr_med_k{k}"] = dec(median(u["answer_tokens"] for u in tk if u["top_k"] == k), 0)
        N[f"rr_cap_k{k}"] = str(sum(u["stop_reason"] == "cap" for u in tk if u["top_k"] == k))
    meds = [float(N[f"rr_med_k{k}"]) for k in KS]
    N["rr_med_lo"], N["rr_med_hi"] = dec(min(meds), 0), dec(max(meds), 0)

    # spread between seeds at one setting
    grp = {}
    for u in U:
        grp.setdefault((u["doc_label"], u["sweep_param"], u["sweep_value"], u["query_index"]), []).append(u)
    sd_all = [stdev([u["answer_tokens"] for u in v]) for v in grp.values()]
    sd_cap = [stdev([u["answer_tokens"] for u in v]) for v in grp.values() if v[0]["answer_budget"] == cap]
    assert all(len(v) == cfg["seeds"] for v in grp.values())
    N["seed_sd_n"], N["seed_sd"] = str(len(sd_all)), dec(mean(sd_all), 0)
    N["seed_sd_cap_n"], N["seed_sd_cap"] = str(len(sd_cap)), dec(mean(sd_cap), 0)
    N["seed_sd_cap_lo"], N["seed_sd_cap_hi"] = dec(min(sd_cap), 0), dec(max(sd_cap), 0)
    bc = {(r["doc"], int(r["query_index"])): r for r in rows(RERUN / "analysis/tables/baseline_cells.csv")}
    base = [u for u in g if u["top_k"] == 2 and u["chunk_size"] == 500 and u["chunk_overlap"] == 100]
    cells = {}
    for u in base:
        cells.setdefault((u["doc_label"], u["query_index"]), []).append(u["answer_tokens"])
    lab = {"The-AI-Act": "2021 proposal", "AIA-Trilogue-Coreper": "Council text",
           "Foundation_Models_EU_AI_Act_arxiv_2310.13625": "KYC paper (arXiv)"}
    csd = []
    for (d, qi), v in cells.items():
        assert close(stdev(v), bc[(lab[d], qi)]["std"]) and int(bc[(lab[d], qi)]["size"]) == len(v)
        csd.append(stdev(v))
    N["bc_n"], N["bc_cells"] = str(len(next(iter(cells.values())))), str(len(cells))
    N["bc_sd"], N["bc_sd_lo"], N["bc_sd_hi"] = dec(mean(csd), 0), dec(min(csd), 0), dec(max(csd), 0)
    N["bc_mean"] = dec(mean(u["answer_tokens"] for u in base), 0)

    # March against the rerun in words (top_k, chunk size, and overlap sweeps)
    sw = ("top_k", "chunk_size", "chunk_overlap")
    N["mw_march"] = dec(mean(int(r["answer_length_words"]) for _, _, r in allrows if r["sweep_param"] in sw), 0)
    for r in rows(RERUN / "analysis/tables/march_vs_rerun_words.csv"):
        p, v = r["setting"], int(r["value"])
        mm = [int(x["answer_length_words"]) for _, _, x in allrows if x["sweep_param"] == p and int(x[p]) == v]
        rr = [u["answer_length_words"] for u in U if u["sweep_param"] == p and u[p] == v]
        assert close(mean(mm), r["march_mean_words"]) and close(mean(rr), r["rerun_mean_words"])
    N["mw_rerun"] = dec(mean(u["answer_length_words"] for u in U if u["sweep_param"] in sw), 0)

    # time
    gen_s = sum(u["generation_time_sec"] for u in U)
    assert close(gen_s, done["generation_seconds_total"], 1e-4)
    N["rr_gen_min"] = dec(gen_s / 60, 1)
    N["rr_ms_tok"] = dec(1000 * gen_s / sum(u["generated_tokens"] for u in U), 1)
    N["rr_session_s"] = comma(round(done["seconds_this_session"]))
    N["rr_session_h"] = dec(done["seconds_this_session"] / 3600, 2)

    # ------------------------------------------------------------ March timing
    for tag, _ in DOCS:
        for run in RUNS:
            v = S[(run, tag)]
            N[f"gen_{run}_{tag}"] = dec(mean(float(r["generation_time_sec"]) for r in v), 2)
            N[f"ret_{run}_{tag}"] = dec(1000 * mean(float(r["retrieval_time_sec"]) for r in v), 1)
            N[f"sum_{run}_{tag}"] = dec(sum(float(r["total_time_sec"]) for r in v), 1)
            N[f"share_{run}_{tag}"] = dec(100 * sum(float(r["generation_time_sec"]) for r in v)
                                          / sum(float(r["total_time_sec"]) for r in v), 2)
        N[f"speed_{tag}"] = dec(mean(float(r["generation_time_sec"]) for r in S[("cpu", tag)])
                                / mean(float(r["generation_time_sec"]) for r in S[("gpu", tag)]), 2)
    for run in RUNS:
        tot = sum(float(r["total_time_sec"]) for (rr, _), v in S.items() if rr == run for r in v)
        N[f"sum_{run}"] = comma(round(tot))
        N[f"sum_{run}_min"] = dec(tot / 60, 1)
        ret = [1000 * float(r["retrieval_time_sec"]) for (rr, _), v in S.items() if rr == run for r in v]
        N[f"ret_{run}_max"] = dec(max(ret), 1)
        gens = [float(N[f"gen_{run}_{t}"]) for t, _ in DOCS]
        N[f"gen_{run}_lo"], N[f"gen_{run}_hi"] = dec(min(gens), 2), dec(max(gens), 2)
    sp = [float(N[f"speed_{t}"]) for t, _ in DOCS]
    N["speed_lo"], N["speed_hi"] = dec(min(sp), 2), dec(max(sp), 2)
    share_min = min(100 * sum(float(r["generation_time_sec"]) for r in v) / sum(float(r["total_time_sec"]) for r in v)
                    for v in S.values())
    N["share_floor"] = str(Decimal(repr(share_min)).quantize(Decimal("0.1"), rounding="ROUND_FLOOR"))
    # the 36 identical baseline rows per run
    for run in RUNS:
        b = [r for (rr, _), v in S.items() if rr == run for r in v if all(int(r[p]) == x for p, x in BASE.items())]
        assert len(b) == 36
        N[f"bgen_{run}"] = dec(mean(float(r["generation_time_sec"]) for r in b), 2)
        N[f"bn_{run}"] = str(len(b))
    N["bspeed"] = dec(mean(float(r["generation_time_sec"]) for (rr, _), v in S.items() if rr == "cpu" for r in v
                           if all(int(r[p]) == x for p, x in BASE.items()))
                      / mean(float(r["generation_time_sec"]) for (rr, _), v in S.items() if rr == "gpu" for r in v
                             if all(int(r[p]) == x for p, x in BASE.items())), 2)
    plot_time = {}
    for k in KS:
        m = {run: mean(float(r["generation_time_sec"]) for (rr, t), v in S.items() if rr == run for r in v
                       if r["sweep_param"] == "top_k" and int(r["top_k"]) == k) for run in RUNS}
        plot_time[k] = m
        N[f"tk_gpu_{k}"], N[f"tk_cpu_{k}"] = dec(m["gpu"], 2), dec(m["cpu"], 2)
        N[f"tk_ratio_{k}"] = dec(m["cpu"] / m["gpu"], 2)
    gk = [plot_time[k]["gpu"] for k in KS]
    N["tk_gpu_lo"], N["tk_gpu_hi"] = dec(min(gk), 2), dec(max(gk), 2)
    # The answers were sampled, so their lengths differ between the machines. At top_k 1: mean re-encoded answer
    # tokens and generation time per answer token (summed time over summed tokens), from original_rows.csv joined
    # to the sweep rows by file row.
    for run, orun in (("gpu", "colab"), ("cpu", "local")):
        toks = secs = 0
        n1 = 0
        for o in O:
            if o["run"] != orun or o["sweep_param"] != "top_k" or int(o["top_k"]) != 1:
                continue
            tag = next(t for t, d in DOCS if d == o["doc_label"])
            r = S[(run, tag)][int(o["row"]) - 1]
            assert r["query"] == o["query"] and r["sweep_param"] == "top_k" and int(r["top_k"]) == 1
            toks += int(o["answer_tokens"]); secs += float(r["generation_time_sec"]); n1 += 1
        assert n1 == 9
        N[f"tk1_tok_{run}"] = dec(toks / n1, 0)
        N[f"tk1_ms_{run}"] = dec(1000 * secs / toks, 1)
    assert float(N["tk1_tok_cpu"]) < float(N["tk1_tok_gpu"])
    # how much of the CPU-minus-H100 generation time comes from the top_k >= 5 rows
    tot_diff = sum(float(r["generation_time_sec"]) for (rr, _), v in S.items() if rr == "cpu" for r in v) \
        - sum(float(r["generation_time_sec"]) for (rr, _), v in S.items() if rr == "gpu" for r in v)
    k5_diff = sum(float(r["generation_time_sec"]) for (rr, _), v in S.items() if rr == "cpu" for r in v
                  if r["sweep_param"] == "top_k" and int(r["top_k"]) >= 5) \
        - sum(float(r["generation_time_sec"]) for (rr, _), v in S.items() if rr == "gpu" for r in v
              if r["sweep_param"] == "top_k" and int(r["top_k"]) >= 5)
    N["diff_all"], N["diff_k5"] = dec(tot_diff, 0), dec(k5_diff, 0)
    # time per generated token: generation time on the re-encoded answer tokens and the context length
    for run in RUNS:
        v = [r for (rr, _), vv in S.items() if rr == run for r in vv]
        y = [float(r["generation_time_sec"]) for r in v]
        b, r2 = ols([(r["_tokens"], int(r["context_length_chars"]) / 1000) for r in v], y)
        N[f"fit_{run}_ms"] = dec(1000 * b[1], 1)
        N[f"fit_{run}_r2"] = dec(r2, 2)
        N[f"fit_n_{run}"] = str(len(v))
        if run == "cpu":
            N["fit_cpu_ctx"] = dec(b[2], 2)
        else:
            N["fit_gpu_ctx_abs"] = dec(abs(b[2]), 3)            # the H100's context term, in seconds per 1,000 characters
            assert abs(b[2]) < 0.01
    # the H100 run's whole time, from the notebook's log (cell 16)
    nb = json.load(open(ROOT / "hw11_scripts/kamp_hw11_colab.ipynb"))
    log = "".join("".join(o.get("text", "")) for c in nb["cells"] for o in c.get("outputs", []))
    tr = set(re.findall(r"Total runtime:\s+([\d.]+) seconds", log))
    assert len(tr) == 1
    tr = float(tr.pop())
    N["whole_gpu_s"] = f"{tr:,.1f}"
    N["whole_gpu_min"] = dec(tr / 60, 1)
    assert "NVIDIA H100 80GB HBM3" in log
    N["log_prompt"] = comma(re.search(r"\((\d+) > 2048\)", log).group(1))

    return (N, plot_rank, U, plot_time)


# ---------------------------------------------------------------------- tables and plots
def tex_row(cells):
    return " & ".join(cells) + r" \\"


def tables(N, plot_rank, U, plot_time):
    T = {}
    tags = [t for t, _ in DOCS]
    lines = [r"\begin{tabular}{@{}l r r r r r r r@{}}", r"\toprule",
             tex_row(["Document", "Pages", "Words", "Chunks", "Q1", "Q2", "Q3", "Mean"]), r"\midrule"]
    for t in tags:
        lines.append(tex_row([NAME[t], N[f"pages_{t}"], N[f"words_{t}"], N[f"chunks_{t}"],
                              N[f"base_{t}_q1"], N[f"base_{t}_q2"], N[f"base_{t}_q3"], N[f"base_{t}"]]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_docs.tex"] = "\n".join(lines) + "\n"

    lines = [r"\begin{tabular}{@{}r r r r r r r@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{Chunks} & \multicolumn{3}{c}{Mean score of top 2} \\",
             r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
             tex_row(["Size", "2021", "Council", "KYC", "2021", "Council", "KYC"]), r"\midrule"]
    for c in SIZES:
        lines.append(tex_row([comma(c)] + [N[f"nc_{t}_{c}"] for t in tags] + [N[f"sz_{t}_{c}"] for t in tags]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_size.tex"] = "\n".join(lines) + "\n"

    lines = [r"\begin{tabular}{@{}r r r r r r r@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{Change in mean score from 0} & \multicolumn{3}{c}{Realized overlap (chars)} \\",
             r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
             tex_row(["Overlap", "2021", "Council", "KYC", "2021", "Council", "KYC"]), r"\midrule"]
    for o in OVERLAPS:
        d = [N[f"ovd_{t}_{o}"] if o else "" for t in tags]
        if not o:
            d = [f"({N[f'ov_{t}_0']})" for t in tags]
        lines.append(tex_row([str(o)] + d + [N[f"ro_{t}_{o}"] for t in tags]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_overlap.tex"] = "\n".join(lines) + "\n"

    cap = N["cap"]
    lines = [r"\begin{tabular}{@{}r r r r r r@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{March: at budget} & \multicolumn{3}{c}{Rerun} \\",
             r"\cmidrule(lr){2-3}\cmidrule(l){4-6}",
             tex_row(["Budget", "H100", "CPU", "Ended", "At budget", "Median"]), r"\midrule"]
    for b in BUDGETS + [int(cap)]:
        if b == int(cap):
            m1 = m2 = "---"
        else:
            m1 = f"{N[f'mb_gpu_{b}']}/{N[f'mbn_gpu_{b}']}"
            m2 = f"{N[f'mb_cpu_{b}']}/{N[f'mbn_cpu_{b}']}"
        lines.append(tex_row([str(b), m1, m2, f"{N[f'rs_eos_{b}']}/{N[f'rs_n_{b}']}", N[f"rs_cap_{b}"], N[f"rs_med_{b}"]]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    T["table_stops.tex"] = "\n".join(lines) + "\n"

    lines = [r"\begin{tabular}{@{}l r r r@{}}", r"\toprule",
             tex_row(["H100 / CPU", "2021", "Council", "KYC"]), r"\midrule",
             tex_row(["Generation, mean (s)"] + [f"{N[f'gen_gpu_{t}']} / {N[f'gen_cpu_{t}']}" for t in tags]),
             tex_row(["CPU $\\div$ H100"] + [N[f"speed_{t}"] for t in tags]),
             tex_row(["Retrieval, mean (ms)"] + [f"{N[f'ret_gpu_{t}']} / {N[f'ret_cpu_{t}']}" for t in tags]),
             tex_row(["Generation share (\\%)"] + [f"{N[f'share_gpu_{t}']} / {N[f'share_cpu_{t}']}" for t in tags]),
             tex_row(["Summed query time (s)"] + [f"{N[f'sum_gpu_{t}']} / {N[f'sum_cpu_{t}']}" for t in tags]),
             r"\bottomrule", r"\end{tabular}"]
    T["table_time.tex"] = "\n".join(lines) + "\n"

    # Fig. 1: mean of the top k and the k-th chunk's score, by k (H100 run; mean of the three queries)
    pl = ["% Generated by make_numbers.py. Do not edit."]
    for t in tags:
        mk, kth = plot_rank[t]
        pl.append(f"\\def\\rank{t.capitalize()}Mean{{" + " ".join(f"({k},{mk[k]:.4f})" for k in KS) + "}")
        pl.append(f"\\def\\rank{t.capitalize()}Kth{{" + " ".join(f"({k},{kth[k]:.4f})" for k in KS) + "}")
    T["plot_rank.tex"] = "\n".join(pl) + "\n"

    # Fig. 2: rerun answer tokens in the top_k sweep (budget 768), each answer, and the median by k.
    # x is the position of k in the sweep (1 to 8); answers are spread across the slot by document and seed.
    pos = {k: i + 1 for i, k in enumerate(KS)}
    off = {"The-AI-Act": -0.24, "AIA-Trilogue-Coreper": 0.0, "Foundation_Models_EU_AI_Act_arxiv_2310.13625": 0.24}
    tk = [u for u in U if u["sweep_param"] == "top_k"]
    def pts(stop):
        return " ".join(f"({pos[u['top_k']] + off[u['doc_label']] + 0.07 * (u['seed_index'] - 1) + 0.02 * (u['query_index'] - 2):.3f},{u['answer_tokens']})"
                        for u in tk if u["stop_reason"] == stop)
    pl = ["% Generated by make_numbers.py. Do not edit.",
          "\\def\\rerunEos{" + pts("eos") + "}", "\\def\\rerunCap{" + pts("cap") + "}",
          "\\def\\rerunMed{" + " ".join(f"({pos[k]},{N[f'rr_med_k{k}']})" for k in KS) + "}"]
    T["plot_rerun.tex"] = "\n".join(pl) + "\n"

    # Fig. 3: mean generation time by top_k, H100 and CPU (mean of 9 rows each)
    pl = ["% Generated by make_numbers.py. Do not edit.",
          "\\def\\timeGpu{" + " ".join(f"({pos[k]},{plot_time[k]['gpu']:.3f})" for k in KS) + "}",
          "\\def\\timeCpu{" + " ".join(f"({pos[k]},{plot_time[k]['cpu']:.3f})" for k in KS) + "}"]
    T["plot_time.tex"] = "\n".join(pl) + "\n"
    return T


def main():
    N, plot_rank, U, plot_time = compute()
    T = tables(N, plot_rank, U, plot_time)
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
