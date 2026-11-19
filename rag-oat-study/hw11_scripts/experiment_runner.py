# ======================================================================
# Author: Ryan Kamp
# Affiliation: Department of Computer Science, University of Cincinnati
# Location: Cincinnati, OH, USA
# GitHub: https://github.com/ryanjosephkamp
# Course: CS6078 Generative AI
# Assignment: Assignment 11 – Retrieval-Augmented Generation (RAG)
# Date: March 13, 2026
# experiment_runner.py
# ======================================================================

"""
Drives the parametric sweep experiment using a One-at-a-Time (OAT) strategy.
For each parameter, sweeps its values while holding all others at baseline.
Generates per-document result figures and saves results as CSV.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

from hw11_scripts.rag_pipeline import RAGPipeline, load_embedding_model, load_llm_pipeline
from hw11_scripts.utils import PrintoutCapture, section_header


# ── Constants ──────────────────────────────────────────────────────────

QUERIES = [
    "What are prohibited ai practices?",
    "What are the requirements for high-risk AI systems?",
    "How does the Act define transparency obligations for AI?",
]

SWEEP_CONFIG = {
    "top_k":          [1, 2, 3, 5, 7, 10, 15, 20],
    "chunk_size":     [200, 300, 500, 750, 1000, 1500],
    "chunk_overlap":  [0, 50, 100, 150, 200],
    "max_new_tokens": [50, 100, 200, 300, 500],
}

BASELINE_CONFIG = {
    "top_k": 2,
    "chunk_size": 500,
    "chunk_overlap": 100,
    "max_new_tokens": 300,
}

QUICK_SWEEP_CONFIG = {
    "top_k":          [1, 2, 5, 10],
    "chunk_size":     [300, 500, 1000],
    "chunk_overlap":  [0, 100, 200],
    "max_new_tokens": [100, 300],
}

# Short labels for queries (used in legends and filenames)
_QUERY_LABELS = ["Q1: Prohibited practices", "Q2: High-risk requirements", "Q3: Transparency"]


# ── Plotting helpers ───────────────────────────────────────────────────

_PALETTE = sns.color_palette("muted")

def _apply_plot_style():
    plt.style.use("seaborn-v0_8-darkgrid")
    plt.rcParams.update({
        "figure.figsize": (10, 6),
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.2,
    })


# ── Metric extraction ─────────────────────────────────────────────────

def _extract_row(result: dict, sweep_param: str, doc_label: str) -> dict:
    """Convert a RAGPipeline.query() result dict into a flat row for the DataFrame."""
    scores = result["similarity_scores"]
    context = "\n".join(result["context_chunks"])
    return {
        "doc_label": doc_label,
        "sweep_param": sweep_param,
        "query": result["query"],
        "top_k": result["top_k"],
        "chunk_size": result["chunk_size"],
        "chunk_overlap": result["chunk_overlap"],
        "max_new_tokens": result["max_new_tokens"],
        "answer": result["answer"],
        "mean_similarity": float(np.mean(scores)),
        "max_similarity": float(np.max(scores)),
        "min_similarity": float(np.min(scores)),
        "similarity_range": float(np.max(scores) - np.min(scores)),
        "answer_length_chars": result["answer_length_chars"],
        "answer_length_words": result["answer_length_words"],
        "retrieval_time_sec": result["retrieval_time_sec"],
        "generation_time_sec": result["generation_time_sec"],
        "total_time_sec": round(result["retrieval_time_sec"] + result["generation_time_sec"], 4),
        "num_total_chunks": result["num_total_chunks"],
        "context_length_chars": len(context),
        "chunk_coverage_pct": round((result["top_k"] / result["num_total_chunks"]) * 100, 4),
    }


# ── Figure generation ──────────────────────────────────────────────────

def _fig_topk_vs_similarity(df: pd.DataFrame, queries: list, out_path: Path):
    """Line plot: top_k vs mean/max/min similarity, one line per query."""
    _apply_plot_style()
    sub = df[df["sweep_param"] == "top_k"]
    fig, ax = plt.subplots()
    for i, q in enumerate(queries):
        qdf = sub[sub["query"] == q].sort_values("top_k")
        label = _QUERY_LABELS[i] if i < len(_QUERY_LABELS) else f"Q{i+1}"
        ax.plot(qdf["top_k"], qdf["mean_similarity"], marker="o", color=_PALETTE[i], label=f"{label} (mean)")
        ax.fill_between(qdf["top_k"], qdf["min_similarity"], qdf["max_similarity"],
                        alpha=0.15, color=_PALETTE[i])
    ax.set_xlabel("top_k")
    ax.set_ylabel("Cosine Similarity")
    ax.set_title("top_k vs Retrieval Similarity")
    ax.legend(fontsize=8)
    fig.savefig(out_path)
    plt.close(fig)


def _fig_topk_vs_answer_length(df: pd.DataFrame, queries: list, out_path: Path):
    """Line plot: top_k vs answer length in words, one line per query."""
    _apply_plot_style()
    sub = df[df["sweep_param"] == "top_k"]
    fig, ax = plt.subplots()
    for i, q in enumerate(queries):
        qdf = sub[sub["query"] == q].sort_values("top_k")
        label = _QUERY_LABELS[i] if i < len(_QUERY_LABELS) else f"Q{i+1}"
        ax.plot(qdf["top_k"], qdf["answer_length_words"], marker="o", color=_PALETTE[i], label=label)
    ax.set_xlabel("top_k")
    ax.set_ylabel("Answer Length (words)")
    ax.set_title("top_k vs Answer Length")
    ax.legend(fontsize=8)
    fig.savefig(out_path)
    plt.close(fig)


def _fig_chunk_size_vs_num_chunks(df: pd.DataFrame, out_path: Path):
    """Line plot: chunk_size vs number of total chunks."""
    _apply_plot_style()
    sub = df[df["sweep_param"] == "chunk_size"]
    # Take one row per chunk_size (num_total_chunks is the same for all queries)
    dedup = sub.drop_duplicates(subset=["chunk_size"])[["chunk_size", "num_total_chunks"]].sort_values("chunk_size")
    fig, ax = plt.subplots()
    ax.plot(dedup["chunk_size"], dedup["num_total_chunks"], marker="o", color=_PALETTE[0])
    ax.set_xlabel("Chunk Size (characters)")
    ax.set_ylabel("Number of Chunks")
    ax.set_title("Chunk Size vs Total Chunks")
    fig.savefig(out_path)
    plt.close(fig)


def _fig_chunk_size_vs_similarity(df: pd.DataFrame, queries: list, out_path: Path):
    """Line plot: chunk_size vs mean similarity, one line per query."""
    _apply_plot_style()
    sub = df[df["sweep_param"] == "chunk_size"]
    fig, ax = plt.subplots()
    for i, q in enumerate(queries):
        qdf = sub[sub["query"] == q].sort_values("chunk_size")
        label = _QUERY_LABELS[i] if i < len(_QUERY_LABELS) else f"Q{i+1}"
        ax.plot(qdf["chunk_size"], qdf["mean_similarity"], marker="o", color=_PALETTE[i], label=label)
    ax.set_xlabel("Chunk Size (characters)")
    ax.set_ylabel("Mean Cosine Similarity")
    ax.set_title("Chunk Size vs Retrieval Similarity")
    ax.legend(fontsize=8)
    fig.savefig(out_path)
    plt.close(fig)


def _fig_chunk_overlap_vs_similarity(df: pd.DataFrame, queries: list, out_path: Path):
    """Line plot: chunk_overlap vs mean similarity, one line per query."""
    _apply_plot_style()
    sub = df[df["sweep_param"] == "chunk_overlap"]
    fig, ax = plt.subplots()
    for i, q in enumerate(queries):
        qdf = sub[sub["query"] == q].sort_values("chunk_overlap")
        label = _QUERY_LABELS[i] if i < len(_QUERY_LABELS) else f"Q{i+1}"
        ax.plot(qdf["chunk_overlap"], qdf["mean_similarity"], marker="o", color=_PALETTE[i], label=label)
    ax.set_xlabel("Chunk Overlap (characters)")
    ax.set_ylabel("Mean Cosine Similarity")
    ax.set_title("Chunk Overlap vs Retrieval Similarity")
    ax.legend(fontsize=8)
    fig.savefig(out_path)
    plt.close(fig)


def _fig_max_tokens_vs_answer_length(df: pd.DataFrame, queries: list, out_path: Path):
    """Line plot: max_new_tokens vs actual answer length, one line per query."""
    _apply_plot_style()
    sub = df[df["sweep_param"] == "max_new_tokens"]
    fig, ax = plt.subplots()
    for i, q in enumerate(queries):
        qdf = sub[sub["query"] == q].sort_values("max_new_tokens")
        label = _QUERY_LABELS[i] if i < len(_QUERY_LABELS) else f"Q{i+1}"
        ax.plot(qdf["max_new_tokens"], qdf["answer_length_words"], marker="o", color=_PALETTE[i], label=label)
    # Reference line: y = x (token budget)
    ax.set_xlabel("max_new_tokens")
    ax.set_ylabel("Answer Length (words)")
    ax.set_title("max_new_tokens vs Actual Answer Length")
    ax.legend(fontsize=8)
    fig.savefig(out_path)
    plt.close(fig)


def _fig_timing_breakdown(df: pd.DataFrame, queries: list, baseline: dict, out_path: Path):
    """Grouped bar chart: retrieval vs generation time for baseline config across queries."""
    _apply_plot_style()
    sub = df[
        (df["sweep_param"] == "top_k") &
        (df["top_k"] == baseline["top_k"])
    ]
    fig, ax = plt.subplots()
    x = np.arange(len(queries))
    width = 0.35

    retrieval_times = []
    generation_times = []
    for q in queries:
        row = sub[sub["query"] == q]
        if len(row) > 0:
            retrieval_times.append(row.iloc[0]["retrieval_time_sec"])
            generation_times.append(row.iloc[0]["generation_time_sec"])
        else:
            retrieval_times.append(0)
            generation_times.append(0)

    ax.bar(x - width / 2, retrieval_times, width, label="Retrieval", color=_PALETTE[0])
    ax.bar(x + width / 2, generation_times, width, label="Generation", color=_PALETTE[1])

    labels = [_QUERY_LABELS[i] if i < len(_QUERY_LABELS) else f"Q{i+1}" for i in range(len(queries))]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8, rotation=15, ha="right")
    ax.set_ylabel("Time (seconds)")
    ax.set_title("Timing Breakdown (Baseline Config)")
    ax.legend()
    fig.savefig(out_path)
    plt.close(fig)


def _fig_heatmap_similarity(df: pd.DataFrame, queries: list, out_path: Path):
    """Heatmap: top_k (rows) x query (columns), cell value = mean similarity."""
    _apply_plot_style()
    sub = df[df["sweep_param"] == "top_k"]
    pivot = sub.pivot_table(index="top_k", columns="query", values="mean_similarity")
    # Reorder columns to match query order
    pivot = pivot[[q for q in queries if q in pivot.columns]]

    labels = [_QUERY_LABELS[i] if i < len(_QUERY_LABELS) else f"Q{i+1}" for i, q in enumerate(queries) if q in pivot.columns]

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        pivot, annot=True, fmt=".3f", cmap="YlOrRd_r", ax=ax,
        xticklabels=labels, yticklabels=True, cbar_kws={"label": "Mean Similarity"},
    )
    ax.set_xlabel("Query")
    ax.set_ylabel("top_k")
    ax.set_title("Mean Similarity: top_k x Query")
    fig.savefig(out_path)
    plt.close(fig)


def _generate_all_figures(df: pd.DataFrame, queries: list, baseline: dict,
                          output_dir: Path, printout: PrintoutCapture = None):
    """Generate all 8 per-document figures and save to output_dir."""
    figs = {
        "topk_vs_similarity": lambda p: _fig_topk_vs_similarity(df, queries, p),
        "topk_vs_answer_length": lambda p: _fig_topk_vs_answer_length(df, queries, p),
        "chunk_size_vs_num_chunks": lambda p: _fig_chunk_size_vs_num_chunks(df, p),
        "chunk_size_vs_similarity": lambda p: _fig_chunk_size_vs_similarity(df, queries, p),
        "chunk_overlap_vs_similarity": lambda p: _fig_chunk_overlap_vs_similarity(df, queries, p),
        "max_tokens_vs_answer_length": lambda p: _fig_max_tokens_vs_answer_length(df, queries, p),
        "timing_breakdown": lambda p: _fig_timing_breakdown(df, queries, baseline, p),
        "heatmap_similarity_topk_query": lambda p: _fig_heatmap_similarity(df, queries, p),
    }

    for name, gen_fn in figs.items():
        path = output_dir / f"{name}.png"
        gen_fn(path)
        print(f"[experiment_runner]   Saved figure: {name}.png")
        if printout is not None:
            printout.add_figure(str(path), name.replace("_", " ").title())


# ── Main sweep function ───────────────────────────────────────────────

def run_parametric_sweep(
    pdf_path: Path,
    doc_label: str,
    output_dir: Path,
    sweep_config: dict = None,
    baseline_config: dict = None,
    queries: list = None,
    embedding_model=None,
    llm_pipeline=None,
    printout: PrintoutCapture = None,
) -> pd.DataFrame:
    """
    Runs the full OAT parametric sweep for one document.
    Returns a DataFrame with one row per run and columns for all metrics + parameters.
    Saves all figures to output_dir.
    Saves results CSV to output_dir.
    """
    if sweep_config is None:
        sweep_config = SWEEP_CONFIG
    if baseline_config is None:
        baseline_config = BASELINE_CONFIG
    if queries is None:
        queries = QUERIES

    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    section_header(f"Parametric Sweep: {doc_label}")

    # ── Load models once ────────────────────────────────────────────
    if embedding_model is None:
        embedding_model = load_embedding_model()
    if llm_pipeline is None:
        llm_pipeline = load_llm_pipeline()

    rows = []

    # Count total runs for progress bar
    total_runs = (
        len(sweep_config.get("top_k", [])) * len(queries)
        + len(sweep_config.get("chunk_size", [])) * len(queries)
        + len(sweep_config.get("chunk_overlap", [])) * len(queries)
        + len(sweep_config.get("max_new_tokens", [])) * len(queries)
    )

    pbar = tqdm(total=total_runs, desc=f"Sweep [{doc_label}]", unit="run")

    # ── 1. top_k sweep ──────────────────────────────────────────────
    #    Single pipeline instance (baseline chunk_size/overlap)
    print(f"\n[experiment_runner] top_k sweep: {sweep_config.get('top_k', [])}")
    pipe = RAGPipeline(
        pdf_path,
        chunk_size=baseline_config["chunk_size"],
        chunk_overlap=baseline_config["chunk_overlap"],
        embedding_model=embedding_model,
        llm_pipeline=llm_pipeline,
    )
    for top_k_val in sweep_config.get("top_k", []):
        for q in queries:
            result = pipe.query(q, top_k=top_k_val, max_new_tokens=baseline_config["max_new_tokens"])
            rows.append(_extract_row(result, "top_k", doc_label))
            pbar.update(1)

    # ── 2. chunk_size sweep ─────────────────────────────────────────
    #    New pipeline per value (different chunking/embedding)
    print(f"\n[experiment_runner] chunk_size sweep: {sweep_config.get('chunk_size', [])}")
    for cs_val in sweep_config.get("chunk_size", []):
        pipe_cs = RAGPipeline(
            pdf_path,
            chunk_size=cs_val,
            chunk_overlap=baseline_config["chunk_overlap"],
            embedding_model=embedding_model,
            llm_pipeline=llm_pipeline,
        )
        for q in queries:
            result = pipe_cs.query(q, top_k=baseline_config["top_k"],
                                   max_new_tokens=baseline_config["max_new_tokens"])
            rows.append(_extract_row(result, "chunk_size", doc_label))
            pbar.update(1)

    # ── 3. chunk_overlap sweep ──────────────────────────────────────
    #    New pipeline per value (different chunking/embedding)
    print(f"\n[experiment_runner] chunk_overlap sweep: {sweep_config.get('chunk_overlap', [])}")
    for co_val in sweep_config.get("chunk_overlap", []):
        # Ensure overlap < chunk_size
        if co_val >= baseline_config["chunk_size"]:
            print(f"[experiment_runner]   Skipping overlap={co_val} (>= chunk_size={baseline_config['chunk_size']})")
            pbar.update(len(queries))
            continue
        pipe_co = RAGPipeline(
            pdf_path,
            chunk_size=baseline_config["chunk_size"],
            chunk_overlap=co_val,
            embedding_model=embedding_model,
            llm_pipeline=llm_pipeline,
        )
        for q in queries:
            result = pipe_co.query(q, top_k=baseline_config["top_k"],
                                   max_new_tokens=baseline_config["max_new_tokens"])
            rows.append(_extract_row(result, "chunk_overlap", doc_label))
            pbar.update(1)

    # ── 4. max_new_tokens sweep ─────────────────────────────────────
    #    Reuse baseline pipeline (same chunking), vary generation param
    print(f"\n[experiment_runner] max_new_tokens sweep: {sweep_config.get('max_new_tokens', [])}")
    for mnt_val in sweep_config.get("max_new_tokens", []):
        for q in queries:
            result = pipe.query(q, top_k=baseline_config["top_k"], max_new_tokens=mnt_val)
            rows.append(_extract_row(result, "max_new_tokens", doc_label))
            pbar.update(1)

    pbar.close()

    # ── Build DataFrame ─────────────────────────────────────────────
    df = pd.DataFrame(rows)

    # ── Save CSV ────────────────────────────────────────────────────
    csv_path = output_dir / f"sweep_results_{doc_label}.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n[experiment_runner] Results CSV saved: {csv_path}")

    # ── Generate figures ────────────────────────────────────────────
    print("[experiment_runner] Generating figures ...")
    _generate_all_figures(df, queries, baseline_config, output_dir, printout)

    # ── Print summary ───────────────────────────────────────────────
    section_header(f"Sweep Summary: {doc_label}")
    print(f"  Total runs:  {len(df)}")
    print(f"  Parameters:  {list(sweep_config.keys())}")
    print(f"  Queries:     {len(queries)}")
    print(f"  Output dir:  {output_dir}")
    print()

    return df
