"""
Summarize a rerun.py results folder.

Reads units.csv, original_rows.csv, run_config.json, DONE.json, and env/, and
writes summary.md and tables/*.csv into --out. Every sentence in summary.md is
computed from those files.

Usage:
    python hw11_rerun/analyze.py --results RESULTS/rag-rerun --out RESULTS/rag-rerun/analysis
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

LABELS = {"The-AI-Act": "2021 proposal", "AIA-Trilogue-Coreper": "Council text",
          "Foundation_Models_EU_AI_Act_arxiv_2310.13625": "KYC paper (arXiv)"}


def pct(a, b):
    return f"{a} of {b} ({100 * a / b:.0f}%)" if b else f"{a} of 0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res, out = Path(args.results), Path(args.out)
    (out / "tables").mkdir(parents=True, exist_ok=True)

    cfg = json.loads((res / "run_config.json").read_text())
    done = json.loads((res / "DONE.json").read_text())
    sessions = sorted((res / "env").glob("session-*.json"))
    env = json.loads(sessions[-1].read_text()) if sessions else {}
    u = pd.read_csv(res / "units.csv")
    u["doc"] = u.doc_label.map(LABELS).fillna(u.doc_label)
    cap = cfg["answer_cap"]
    window = int(u.window.iloc[0]) if "window" in u else int(env.get("window", 2048))
    lines = []
    say = lines.append

    say("# Rerun summary")
    say("")
    gpu = env.get("gpu", {})
    say(f"- Units: {len(u)} answers ({cfg['seeds']} seeds, {u.doc_label.nunique()} documents, "
        f"{len(cfg['settings'])} settings, {len(cfg['queries'])} queries){'; smoke test' if cfg['smoke'] else ''}.")
    say(f"- Generator window {window} tokens; answer budget {cap} tokens outside the max_new_tokens sweep; "
        f"decoding {cfg['decoding']}; dtype {cfg['dtype']}.")
    say(f"- Device: {gpu.get('name', '?')} ({gpu.get('device', '?')}); torch {env.get('versions', {}).get('torch')}, "
        f"transformers {env.get('versions', {}).get('transformers')}, sentence-transformers "
        f"{env.get('versions', {}).get('sentence-transformers')}; git {env.get('git', {}).get('commit', '?')[:7]}.")
    say(f"- Generation time, all answers: {u.generation_time_sec.sum() / 60:.1f} minutes; "
        f"{u.answer_tokens.sum():,} answer tokens ({1000 * u.generation_time_sec.sum() / max(u.generated_tokens.sum(), 1):.1f} ms "
        f"per generated token).")

    # Retrieval against March
    say("")
    say("## Retrieval against the March runs")
    o = pd.read_csv(res / "original_rows.csv") if (res / "original_rows.csv").exists() else pd.DataFrame()
    if len(o) and "prompt_tokens" in o:
        m = o.dropna(subset=["prompt_tokens"])
        say(f"- Logged rows matched to a rerun setting: {len(m)} of {len(o)}. Context length in characters equal: "
            f"{pct(int(m.context_chars_equal.astype(bool).sum()), len(m))}; chunk count equal: "
            f"{pct(int(m.chunk_count_equal.astype(bool).sum()), len(m))}; largest score difference "
            f"{m.score_abs_diff.astype(float).max():.1e}.")
        # March prompts and overflow
        say("")
        say("## The March rows: prompt length and the window")
        m = m.assign(doc=m.doc_label.map(LABELS).fillna(m.doc_label))
        t = (m[m.run == m.run.iloc[0]].groupby(["top_k"]).prompt_tokens.agg(["min", "max"]).astype(int))
        say("- Prompt tokens with every retrieved chunk, by top_k (min to max over documents, queries, and sweeps): "
            + "; ".join(f"{k}: {r['min']} to {r['max']}" for k, r in t.iterrows()) + ".")
        for run, g in m.groupby("run"):
            po = g[g.prompt_over_window.astype(bool)]
            so = g[g.sequence_over_window.astype(bool)]
            could = g[g.prompt_tokens + g.max_new_tokens > window]
            say(f"- {run}: prompt alone over {window} tokens in {len(po)} rows "
                f"({', '.join(sorted({f'{d} top_k {k}' for d, k in zip(po.doc, po.top_k)})) or 'none'}); "
                f"prompt plus logged answer over the window in {len(so)} rows (top_k values "
                f"{sorted(set(so.top_k.astype(int)))}); prompt plus the answer budget over the window in {len(could)} rows.")
        o2 = m.assign(over=m.sequence_over_window.astype(bool))
        o2.groupby(["run", "doc", "top_k"]).agg(rows=("over", "size"), sequence_over=("over", "sum"),
                                                prompt_min=("prompt_tokens", "min"),
                                                prompt_max=("prompt_tokens", "max")).reset_index().to_csv(
            out / "tables/original_overflow.csv", index=False)
        say("")
        say("## The March answers at their budget (re-encoded length within 2 tokens of max_new_tokens)")
        for run, g in m.groupby("run"):
            c = g.groupby("max_new_tokens").answer_at_budget.agg(lambda x: f"{int(x.astype(bool).sum())}/{len(x)}")
            say(f"- {run}: " + ", ".join(f"{b} tokens {v}" for b, v in c.items()) + ".")

    # Packing
    say("")
    say("## Packing in the rerun")
    tk = u[u.sweep_param == "top_k"]
    pk = tk.groupby(["doc", "top_k"]).agg(k_used_mean=("k_used", "mean"), k_used_min=("k_used", "min"),
                                          dropped_mean=("chunks_dropped", "mean"),
                                          prompt_min=("prompt_tokens", "min"), prompt_max=("prompt_tokens", "max"),
                                          full_prompt_max=("prompt_tokens_full", "max")).reset_index()
    pk.to_csv(out / "tables/packing.csv", index=False)
    say(f"- Answers with at least one chunk dropped: {pct(int((u.chunks_dropped > 0).sum()), len(u))}; "
        f"by sweep: " + ", ".join(f"{s} {int((g.chunks_dropped > 0).sum())}/{len(g)}" for s, g in u.groupby("sweep_param")) + ".")
    by_k = tk.groupby("top_k").agg(used=("k_used", "mean"), lo=("k_used", "min"), hi=("k_used", "max"))
    say("- Chunks kept by top_k (mean, range): " + "; ".join(
        f"{k}: {r.used:.1f} ({int(r.lo)} to {int(r.hi)})" for k, r in by_k.iterrows()) + ".")
    say(f"- Largest packed prompt: {u.prompt_tokens.max()} tokens; budget left for prompts at the cap: {window - cap}.")

    # Stop reasons
    say("")
    say("## Where answers stopped")
    st = u.groupby("answer_budget").agg(n=("stop_reason", "size"), eos=("stop_reason", lambda x: (x == "eos").sum()),
                                        cap=("stop_reason", lambda x: (x == "cap").sum()),
                                        median_tokens=("answer_tokens", "median"),
                                        p90_tokens=("answer_tokens", lambda x: x.quantile(0.9)),
                                        median_words=("answer_length_words", "median")).reset_index()
    st.to_csv(out / "tables/stop_reasons.csv", index=False)
    for _, r in st.iterrows():
        say(f"- Budget {int(r.answer_budget)}: {int(r.n)} answers; ended at end-of-text {pct(int(r.eos), int(r.n))}, "
            f"at the budget {int(r.cap)}; median {r.median_tokens:.0f} tokens ({r.median_words:.0f} words), "
            f"90th percentile {r.p90_tokens:.0f}.")
    eos = u[(u.answer_budget == cap) & (u.stop_reason == "eos")]
    if len(eos):
        say(f"- Answers that ended on their own at budget {cap}: median {eos.answer_tokens.median():.0f} tokens, "
            f"longest {eos.answer_tokens.max()}.")

    # Answer length against the settings
    say("")
    say(f"## Answer length against the retrieval settings (budget {cap}, all seeds)")
    rows = []
    for p in ["top_k", "chunk_size", "chunk_overlap"]:
        g = u[(u.sweep_param == p)]
        if g[p].nunique() < 2:
            continue
        r_all = stats.spearmanr(g[p], g.answer_tokens)
        e = g[g.stop_reason == "eos"]
        r_eos = stats.spearmanr(e[p], e.answer_tokens) if e[p].nunique() > 1 and len(e) > 2 else (np.nan, np.nan)
        med = g.groupby(p).answer_tokens.median()
        capshare = g.groupby(p).stop_reason.apply(lambda x: (x == "cap").mean())
        rows.append({"setting": p, "n": len(g), "rho": r_all[0], "p": r_all[1], "n_eos": len(e), "rho_eos": r_eos[0],
                     "p_eos": r_eos[1]})
        say(f"- {p}: Spearman rho {r_all[0]:+.2f} (p {r_all[1]:.2g}, n {len(g)}); ended at end-of-text only: "
            f"{r_eos[0]:+.2f} (p {r_eos[1]:.2g}, n {len(e)}). Median tokens by value: "
            + ", ".join(f"{v}: {m:.0f}" for v, m in med.items()) + "; share at the budget: "
            + ", ".join(f"{v}: {c:.0%}" for v, c in capshare.items()) + ".")
    pd.DataFrame(rows).to_csv(out / "tables/length_trends.csv", index=False)
    say("- Three tests on the same answers; p values are unadjusted.")

    # Noise
    say("")
    say("## Spread between identical settings")
    base = u[(u.answer_budget == cap) & (u.top_k == cfg["original_baseline"]["top_k"])
             & (u.chunk_size == cfg["original_baseline"]["chunk_size"])
             & (u.chunk_overlap == cfg["original_baseline"]["chunk_overlap"])]
    cells = base.groupby(["doc", "query_index"]).answer_tokens
    sd = cells.std(ddof=1)
    say(f"- Baseline setting (top_k {cfg['original_baseline']['top_k']}, chunk {cfg['original_baseline']['chunk_size']}, "
        f"overlap {cfg['original_baseline']['chunk_overlap']}, budget {cap}): {len(base)} answers in {len(sd)} "
        f"document-query cells ({int(cells.size().median())} per cell); within-cell SD of answer tokens "
        f"{sd.mean():.0f} on average (sample SD; {sd.min():.0f} to {sd.max():.0f}).")
    if cfg["seeds"] > 1:
        keys = ["doc_label", "sweep_param", "sweep_value", "query_index"]
        seeds = u.groupby(keys).answer_tokens.std(ddof=1)
        at_cap = u[u.answer_budget == cap].groupby(keys).answer_tokens.std(ddof=1)
        below = u[u.answer_budget < cap].groupby(keys).answer_tokens.std(ddof=1)
        say(f"- Same setting, different seeds: SD of answer tokens {seeds.mean():.0f} on average over {len(seeds)} "
            f"seed groups, one per document, query, and sweep value (a setting in more than one sweep, such as "
            f"the baseline, is counted in each). At the {cap}-token budget: {at_cap.mean():.0f} over {len(at_cap)} "
            f"groups ({at_cap.min():.0f} to {at_cap.max():.0f}); at the smaller budgets: {below.mean():.0f} over "
            f"{len(below)}.")
    base.groupby(["doc", "query_index"]).answer_tokens.agg(["size", "mean", "std", "min", "max"]).reset_index().to_csv(
        out / "tables/baseline_cells.csv", index=False)

    # Against March
    if len(o):
        say("")
        say("## Answer words, March (300-token budget) against the rerun (budget %d)" % cap)
        mm = o[o.max_new_tokens.astype(int) == 300].copy()
        cmp_rows = []
        for p in ["top_k", "chunk_size", "chunk_overlap"]:
            a = mm[mm.sweep_param == p].groupby(p).answer_length_words.mean()
            b = u[u.sweep_param == p].groupby(p).answer_length_words.mean()
            for v in b.index:
                cmp_rows.append({"setting": p, "value": v, "march_mean_words": a.get(v, np.nan),
                                 "rerun_mean_words": b[v]})
        c = pd.DataFrame(cmp_rows)
        c.to_csv(out / "tables/march_vs_rerun_words.csv", index=False)
        say(f"- Mean words over these sweeps: March {mm[mm.sweep_param.isin(['top_k', 'chunk_size', 'chunk_overlap'])].answer_length_words.mean():.0f}, "
            f"rerun {u[u.sweep_param.isin(['top_k', 'chunk_size', 'chunk_overlap'])].answer_length_words.mean():.0f}.")

    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out / 'summary.md'} and {len(list((out / 'tables').glob('*.csv')))} tables")


if __name__ == "__main__":
    main()
