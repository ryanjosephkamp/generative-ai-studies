# ======================================================================
# Author: Ryan Kamp
# Affiliation: Department of Computer Science, University of Cincinnati
# Location: Cincinnati, OH, USA
# GitHub: https://github.com/ryanjosephkamp
# Course: CS6078 Generative AI
# Assignment: Assignment 11 – Retrieval-Augmented Generation (RAG)
# Date: March 13, 2026
# report_generator.py
# ======================================================================

"""
Generates the comparative markdown report within each experiment folder
and handles saving printout captures to disk.
"""

import os
from pathlib import Path

import pandas as pd

from hw11_scripts.utils import PrintoutCapture, section_header


# ── Comparative report ──────────────────────────────────────────────────

def generate_comparative_report(
    experiment_dir: Path,
    doc_results: dict,
    doc_metadata: dict,
    queries: list,
    printout: PrintoutCapture = None,
) -> Path:
    """
    Generates comparative_report.md in experiment_dir.

    Parameters
    ----------
    experiment_dir : Path
        Top-level experiment folder (e.g., hw11_experiments/exp_20260314_153045/).
    doc_results : dict[str, pd.DataFrame]
        Mapping of doc_label -> DataFrame of sweep results.
    doc_metadata : dict[str, dict]
        Mapping of doc_label -> {"num_pages": int, "num_chunks": int,
                                  "embedding_shape": tuple, "baseline_answer": str, ...}
    queries : list[str]
        The queries used in the experiment.
    printout : PrintoutCapture, optional
        If provided, progress is logged to it.

    Returns
    -------
    Path
        Path to the generated comparative_report.md.
    """
    experiment_dir = Path(experiment_dir)
    doc_labels = list(doc_results.keys())
    timestamp = experiment_dir.name.replace("exp_", "")

    lines = []

    # ── Header ──────────────────────────────────────────────────────
    lines.append("# Comparative Report — RAG Parametric Sweep")
    lines.append("")
    lines.append("## Experiment Metadata")
    lines.append("")
    lines.append(f"- **Timestamp:** {timestamp}")
    lines.append(f"- **Documents:** {', '.join(doc_labels)}")
    lines.append(f"- **Number of queries:** {len(queries)}")

    # Collect parameter ranges from the first DataFrame
    first_df = list(doc_results.values())[0]
    for param in ["top_k", "chunk_size", "chunk_overlap", "max_new_tokens"]:
        if param in first_df.columns:
            param_sub = first_df[first_df["sweep_param"] == param]
            if len(param_sub) > 0:
                vals = sorted(param_sub[param].unique())
                lines.append(f"- **{param} range:** {vals}")

    lines.append("")

    # ── Queries ─────────────────────────────────────────────────────
    lines.append("## Queries")
    lines.append("")
    for i, q in enumerate(queries, 1):
        lines.append(f"{i}. {q}")
    lines.append("")

    # ── Per-document summary table ──────────────────────────────────
    lines.append("## Per-Document Summary")
    lines.append("")
    lines.append("| Document | Pages | Chunks (baseline) | Embedding Shape | Total Sweep Runs |")
    lines.append("|----------|------:|------------------:|----------------:|-----------------:|")
    for label in doc_labels:
        meta = doc_metadata.get(label, {})
        num_pages = meta.get("num_pages", "N/A")
        num_chunks = meta.get("num_chunks", "N/A")
        emb_shape = meta.get("embedding_shape", "N/A")
        total_runs = len(doc_results[label])
        lines.append(f"| {label} | {num_pages} | {num_chunks} | {emb_shape} | {total_runs} |")
    lines.append("")

    # ── Baseline answers ────────────────────────────────────────────
    lines.append("## Baseline Answers (top_k=2, chunk_size=500, overlap=100, max_tokens=300)")
    lines.append("")
    for label in doc_labels:
        meta = doc_metadata.get(label, {})
        baseline_answers = meta.get("baseline_answers", {})
        lines.append(f"### {label}")
        lines.append("")
        if baseline_answers:
            for q, ans in baseline_answers.items():
                lines.append(f"**Q:** {q}")
                lines.append("")
                lines.append(f"> {ans}")
                lines.append("")
        else:
            lines.append("*No baseline answers recorded.*")
            lines.append("")

    # ── Cross-document comparison tables ────────────────────────────
    lines.append("## Cross-Document Comparison")
    lines.append("")

    for param in ["top_k", "chunk_size", "chunk_overlap", "max_new_tokens"]:
        lines.append(f"### Effect of `{param}`")
        lines.append("")

        # Build a table: param_value | doc1_mean_sim | doc2_mean_sim | ...
        header_cols = [f"{param}"] + [f"{label} mean_sim" for label in doc_labels]
        lines.append("| " + " | ".join(header_cols) + " |")
        lines.append("|" + "|".join(["---:" for _ in header_cols]) + "|")

        # Get all unique param values across documents
        all_vals = set()
        for label in doc_labels:
            df = doc_results[label]
            sub = df[df["sweep_param"] == param]
            if len(sub) > 0:
                all_vals.update(sub[param].unique())
        all_vals = sorted(all_vals)

        for val in all_vals:
            row = [str(val)]
            for label in doc_labels:
                df = doc_results[label]
                sub = df[(df["sweep_param"] == param) & (df[param] == val)]
                if len(sub) > 0:
                    mean_sim = sub["mean_similarity"].mean()
                    row.append(f"{mean_sim:.4f}")
                else:
                    row.append("—")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

        # Answer length comparison
        ans_header = [f"{param}"] + [f"{label} mean_ans_words" for label in doc_labels]
        lines.append("| " + " | ".join(ans_header) + " |")
        lines.append("|" + "|".join(["---:" for _ in ans_header]) + "|")

        for val in all_vals:
            row = [str(val)]
            for label in doc_labels:
                df = doc_results[label]
                sub = df[(df["sweep_param"] == param) & (df[param] == val)]
                if len(sub) > 0:
                    mean_words = sub["answer_length_words"].mean()
                    row.append(f"{mean_words:.1f}")
                else:
                    row.append("—")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    # ── Embedded figures ────────────────────────────────────────────
    lines.append("## Selected Figures")
    lines.append("")

    figure_names = [
        "topk_vs_similarity.png",
        "chunk_size_vs_similarity.png",
        "chunk_overlap_vs_similarity.png",
        "heatmap_similarity_topk_query.png",
    ]

    for label in doc_labels:
        doc_dir = experiment_dir / label
        if doc_dir.is_dir():
            lines.append(f"### {label}")
            lines.append("")
            for fig_name in figure_names:
                fig_path = doc_dir / fig_name
                if fig_path.exists():
                    fig_rel = os.path.relpath(fig_path, experiment_dir)
                    caption = fig_name.replace(".png", "").replace("_", " ").title()
                    lines.append(f"![{caption}]({fig_rel})")
                    lines.append("")
                    lines.append(f"*{caption} — {label}*")
                    lines.append("")

    # ── Key findings ────────────────────────────────────────────────
    lines.append("## Key Findings")
    lines.append("")
    lines.extend(_generate_key_findings(doc_results, doc_labels, queries))
    lines.append("")

    # ── Write report ────────────────────────────────────────────────
    report_path = experiment_dir / "comparative_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    msg = f"[report_generator] Comparative report saved: {report_path}"
    print(msg)
    if printout is not None:
        section_header("Comparative Report Generated")

    return report_path


def _generate_key_findings(doc_results: dict, doc_labels: list, queries: list) -> list:
    """Generate bullet-point key findings from cross-document comparison."""
    findings = []

    if len(doc_labels) < 2:
        findings.append("- Only one document was analyzed; cross-document comparison is not applicable.")
        return findings

    # 1. Compare baseline mean similarity across documents
    baseline_sims = {}
    for label in doc_labels:
        df = doc_results[label]
        baseline_rows = df[
            (df["sweep_param"] == "top_k") & (df["top_k"] == 2)
        ]
        if len(baseline_rows) > 0:
            baseline_sims[label] = baseline_rows["mean_similarity"].mean()

    if baseline_sims:
        best_label = max(baseline_sims, key=baseline_sims.get)
        worst_label = min(baseline_sims, key=baseline_sims.get)
        findings.append(
            f"- **Baseline similarity:** {best_label} achieved the highest mean similarity "
            f"({baseline_sims[best_label]:.4f}), while {worst_label} had the lowest "
            f"({baseline_sims[worst_label]:.4f})."
        )

    # 2. top_k sensitivity
    for label in doc_labels:
        df = doc_results[label]
        topk_sub = df[df["sweep_param"] == "top_k"]
        if len(topk_sub) > 0:
            grouped = topk_sub.groupby("top_k")["mean_similarity"].mean()
            if len(grouped) >= 2:
                drop = grouped.iloc[0] - grouped.iloc[-1]
                findings.append(
                    f"- **top_k sensitivity ({label}):** Mean similarity dropped by "
                    f"{drop:.4f} from top_k={grouped.index[0]} to top_k={grouped.index[-1]}."
                )

    # 3. Chunk size effect on number of chunks
    for label in doc_labels:
        df = doc_results[label]
        cs_sub = df[df["sweep_param"] == "chunk_size"]
        if len(cs_sub) > 0:
            chunks_range = cs_sub.groupby("chunk_size")["num_total_chunks"].first()
            if len(chunks_range) >= 2:
                findings.append(
                    f"- **Chunk granularity ({label}):** Chunk count ranged from "
                    f"{int(chunks_range.min())} (chunk_size={chunks_range.idxmin()}) to "
                    f"{int(chunks_range.max())} (chunk_size={chunks_range.idxmax()})."
                )

    # 4. Answer length variability across max_new_tokens
    for label in doc_labels:
        df = doc_results[label]
        mnt_sub = df[df["sweep_param"] == "max_new_tokens"]
        if len(mnt_sub) > 0:
            mean_len = mnt_sub.groupby("max_new_tokens")["answer_length_words"].mean()
            if len(mean_len) >= 2:
                findings.append(
                    f"- **Token budget utilization ({label}):** Average answer length ranged from "
                    f"{mean_len.min():.0f} to {mean_len.max():.0f} words as max_new_tokens "
                    f"increased from {mean_len.index[0]} to {mean_len.index[-1]}."
                )

    if not findings:
        findings.append("- No significant cross-document differences were identified.")

    return findings


# ── Printout saving ─────────────────────────────────────────────────────

def save_printout(
    printout: PrintoutCapture,
    printout_dir: Path,
    timestamp: str,
    doc_labels: list,
    config_summary: str,
) -> Path:
    """
    Saves the captured printout as a markdown file.

    Parameters
    ----------
    printout : PrintoutCapture
        The capture object with buffered output.
    printout_dir : Path
        Directory to save the printout (hw11_printouts/).
    timestamp : str
        Experiment timestamp string.
    doc_labels : list[str]
        Labels of documents used in the experiment.
    config_summary : str
        Short summary of config (e.g., "full" or "quick").

    Returns
    -------
    Path
        Path to the saved markdown file.
    """
    printout_dir = Path(printout_dir)
    printout_dir.mkdir(parents=True, exist_ok=True)

    labels_str = "_".join(doc_labels)
    filename = f"printout_{timestamp}_{labels_str}_{config_summary}.md"
    filepath = printout_dir / filename

    printout.save(filepath)

    print(f"[report_generator] Printout saved: {filepath}")
    return filepath
