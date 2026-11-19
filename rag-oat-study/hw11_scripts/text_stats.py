# ======================================================================
# Author: Ryan Kamp
# Affiliation: Department of Computer Science, University of Cincinnati
# Location: Cincinnati, OH, USA
# GitHub: https://github.com/ryanjosephkamp
# Course: CS6078 Generative AI
# Assignment: Assignment 11 – Retrieval-Augmented Generation (RAG)
# Date: March 13, 2026
# text_stats.py
# ======================================================================

"""
Computes descriptive statistics and generates visualizations for a PDF
document.  Produces a markdown report, CSV summary, and PNG figures
saved to the specified output directory.
"""

import re
import csv
from pathlib import Path
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for figure generation
import matplotlib.pyplot as plt
import seaborn as sns
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from hw11_scripts.utils import PrintoutCapture, section_header


# ── Stop words (common English) ────────────────────────────────────────

STOP_WORDS = frozenset({
    "the", "and", "of", "to", "in", "a", "is", "that", "for", "it",
    "with", "as", "was", "on", "are", "be", "by", "this", "an", "at",
    "or", "not", "from", "but", "have", "has", "had", "which", "they",
    "its", "been", "were", "their", "will", "can", "may", "shall",
    "should", "would", "could", "such", "than", "other", "into", "more",
    "no", "if", "any", "all", "each", "where", "when", "who", "also",
    "after", "before", "between", "through", "under", "above", "so",
    "about", "up", "out", "do", "did", "does", "only", "very", "own",
    "most", "some", "what", "there", "these", "those", "them", "then",
    "he", "she", "we", "you", "i", "me", "my", "our", "your", "his",
    "her", "us", "s", "t", "d", "re", "ve", "ll", "m",
})

# Documents whose word lists and word-frequency chart are not written. The
# Council text (AIA-Trilogue-Coreper) is marked LIMITE.
NO_WORD_LISTS = frozenset({"AIA-Trilogue-Coreper"})


# ── Plotting style ─────────────────────────────────────────────────────

_PALETTE = sns.color_palette("muted")

def _apply_plot_style():
    """Apply a consistent plotting style for all figures."""
    plt.style.use("seaborn-v0_8-darkgrid")
    plt.rcParams.update({
        "figure.figsize": (10, 6),
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.2,
    })


# ── Internal helpers ────────────────────────────────────────────────────

def _tokenize(text: str) -> list[str]:
    """Lowercase word tokenization (letters and apostrophes only)."""
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())


def _split_sentences(text: str) -> list[str]:
    """Approximate sentence splitting on .!? boundaries."""
    sentences = re.split(r"[.!?]+", text)
    return [s.strip() for s in sentences if s.strip()]


# ── Figure generation ───────────────────────────────────────────────────

def _fig_page_length_distribution(page_char_counts: list[int], out_path: Path):
    """Bar chart of character count per page."""
    _apply_plot_style()
    fig, ax = plt.subplots()
    pages = list(range(1, len(page_char_counts) + 1))
    ax.bar(pages, page_char_counts, color=_PALETTE[0], edgecolor="white", linewidth=0.3)
    ax.set_xlabel("Page Number")
    ax.set_ylabel("Character Count")
    ax.set_title("Character Count per Page")
    fig.savefig(out_path)
    plt.close(fig)


def _fig_chunk_length_distribution(chunk_char_lengths: list[int], out_path: Path):
    """Histogram of chunk lengths (characters)."""
    _apply_plot_style()
    fig, ax = plt.subplots()
    ax.hist(chunk_char_lengths, bins=30, color=_PALETTE[1], edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Chunk Length (characters)")
    ax.set_ylabel("Frequency")
    ax.set_title("Chunk Length Distribution")
    fig.savefig(out_path)
    plt.close(fig)


def _fig_word_frequency_top30(word_counts: list[tuple[str, int]], out_path: Path):
    """Horizontal bar chart of top 30 words (excluding stop words)."""
    _apply_plot_style()
    words, counts = zip(*word_counts[:30]) if word_counts else ([], [])
    fig, ax = plt.subplots()
    y_pos = list(range(len(words)))
    ax.barh(y_pos, counts, color=_PALETTE[2], edgecolor="white", linewidth=0.3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(words)
    ax.invert_yaxis()
    ax.set_xlabel("Frequency")
    ax.set_title("Top 30 Most Frequent Words (Excluding Stop Words)")
    fig.savefig(out_path)
    plt.close(fig)


def _fig_sentence_length_distribution(sentence_word_counts: list[int], out_path: Path):
    """Histogram of sentence lengths (word count)."""
    _apply_plot_style()
    fig, ax = plt.subplots()
    ax.hist(sentence_word_counts, bins=30, color=_PALETTE[3], edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Sentence Length (words)")
    ax.set_ylabel("Frequency")
    ax.set_title("Sentence Length Distribution")
    fig.savefig(out_path)
    plt.close(fig)


def _fig_chunk_word_count_distribution(chunk_word_counts: list[int], out_path: Path):
    """Histogram of words per chunk."""
    _apply_plot_style()
    fig, ax = plt.subplots()
    ax.hist(chunk_word_counts, bins=30, color=_PALETTE[4], edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Words per Chunk")
    ax.set_ylabel("Frequency")
    ax.set_title("Chunk Word Count Distribution")
    fig.savefig(out_path)
    plt.close(fig)


# ── Report generation ──────────────────────────────────────────────────

def _build_stats_report(doc_label: str, stats: dict, output_dir: Path) -> str:
    """Build a markdown report string from computed stats."""
    lines = [
        f"# Text Statistics: {doc_label}",
        "",
        "## Document-Level Statistics",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Total Pages | {stats['total_pages']} |",
        f"| Total Characters | {stats['total_characters']:,} |",
        f"| Total Words | {stats['total_words']:,} |",
        f"| Total Sentences | {stats['total_sentences']:,} |",
        f"| Unique Words (Vocabulary) | {stats['unique_words']:,} |",
        f"| Type-Token Ratio (TTR) | {stats['type_token_ratio']:.4f} |",
        f"| Avg Words per Page | {stats['avg_words_per_page']:.1f} |",
        f"| Avg Characters per Page | {stats['avg_chars_per_page']:.1f} |",
        f"| Avg Sentence Length (words) | {stats['avg_sentence_length']:.1f} |",
        "",
        "## Chunk-Level Statistics",
        f"",
        f"*(chunk_size=500, chunk_overlap=100)*",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Total Chunks | {stats['total_chunks']} |",
        f"| Avg Chunk Length (chars) | {stats['avg_chunk_length_chars']:.1f} |",
        f"| Median Chunk Length (chars) | {stats['median_chunk_length_chars']:.1f} |",
        f"| Std Dev Chunk Length (chars) | {stats['std_chunk_length_chars']:.1f} |",
        f"| Min Chunk Length (chars) | {stats['min_chunk_length_chars']} |",
        f"| Max Chunk Length (chars) | {stats['max_chunk_length_chars']} |",
        f"| Avg Words per Chunk | {stats['avg_words_per_chunk']:.1f} |",
        "",
        "## Word Frequency (Top 30, Excluding Stop Words)",
        "",
        "| Rank | Word | Count |",
        "|------|------|-------|",
    ]

    for i, (word, count) in enumerate(stats["top30_no_stopwords"], 1):
        lines.append(f"| {i} | {word} | {count:,} |")

    lines += [
        "",
        "## Word Frequency (Top 30, Including Stop Words)",
        "",
        "| Rank | Word | Count |",
        "|------|------|-------|",
    ]

    for i, (word, count) in enumerate(stats["top30_with_stopwords"], 1):
        lines.append(f"| {i} | {word} | {count:,} |")

    lines += [
        "",
        "## Figures",
        "",
        f"![Page Length Distribution](page_length_distribution.png)",
        "",
        f"![Chunk Length Distribution](chunk_length_distribution.png)",
        "",
        f"![Top 30 Word Frequency](word_frequency_top30.png)",
        "",
        f"![Sentence Length Distribution](sentence_length_distribution.png)",
        "",
        f"![Chunk Word Count Distribution](chunk_word_count_distribution.png)",
        "",
    ]

    if doc_label in NO_WORD_LISTS:
        # Leave out both word lists and the word-frequency chart's line.
        start = lines.index("## Word Frequency (Top 30, Excluding Stop Words)")
        figures = lines.index("## Figures")
        chart = lines.index("![Top 30 Word Frequency](word_frequency_top30.png)")
        lines = lines[:start] + lines[figures:chart] + lines[chart + 2:]

    return "\n".join(lines)


def _save_stats_csv(stats: dict, csv_path: Path):
    """Save key metrics as a single-row CSV."""
    # Exclude list-type fields from the CSV
    exclude_keys = {"top30_no_stopwords", "top30_with_stopwords",
                    "page_char_counts", "chunk_char_lengths",
                    "chunk_word_counts", "sentence_word_counts"}
    row = {k: v for k, v in stats.items() if k not in exclude_keys}

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sorted(row.keys()))
        writer.writeheader()
        writer.writerow(row)


# ── Main public function ───────────────────────────────────────────────

def compute_text_stats(
    pdf_path: Path,
    output_dir: Path,
    printout: PrintoutCapture = None,
) -> dict:
    """
    Computes all statistics, generates figures, saves report and CSV.
    Returns a dict of all computed metrics.
    If printout is provided, logs progress and figure references to it.
    """
    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    doc_label = pdf_path.stem

    # ── Load PDF ────────────────────────────────────────────────────
    print(f"[text_stats] Loading PDF: {pdf_path.name}")
    loader = PyPDFLoader(str(pdf_path))
    docs = loader.load()
    total_pages = len(docs)

    # ── Page-level text ─────────────────────────────────────────────
    page_texts = [doc.page_content for doc in docs]
    full_text = "\n".join(page_texts)

    # ── Document-level metrics ──────────────────────────────────────
    print("[text_stats] Computing document-level statistics ...")

    page_char_counts = [len(t) for t in page_texts]
    total_characters = sum(page_char_counts)

    all_words = _tokenize(full_text)
    total_words = len(all_words)
    unique_words = len(set(all_words))
    type_token_ratio = unique_words / total_words if total_words > 0 else 0.0

    sentences = _split_sentences(full_text)
    total_sentences = len(sentences)
    sentence_word_counts = [len(_tokenize(s)) for s in sentences]
    avg_sentence_length = float(np.mean(sentence_word_counts)) if sentence_word_counts else 0.0

    avg_words_per_page = total_words / total_pages if total_pages > 0 else 0.0
    avg_chars_per_page = total_characters / total_pages if total_pages > 0 else 0.0

    # ── Word frequency ──────────────────────────────────────────────
    print("[text_stats] Computing word frequencies ...")
    word_counter = Counter(all_words)
    top30_with_stopwords = word_counter.most_common(30)

    filtered_words = [w for w in all_words if w not in STOP_WORDS]
    filtered_counter = Counter(filtered_words)
    top30_no_stopwords = filtered_counter.most_common(30)

    # ── Chunk-level metrics ─────────────────────────────────────────
    print("[text_stats] Chunking document (chunk_size=500, chunk_overlap=100) ...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=100
    )
    chunks = text_splitter.split_documents(docs)
    chunk_texts = [c.page_content for c in chunks]

    chunk_char_lengths = [len(t) for t in chunk_texts]
    chunk_word_counts = [len(_tokenize(t)) for t in chunk_texts]

    total_chunks = len(chunks)
    avg_chunk_length_chars = float(np.mean(chunk_char_lengths)) if chunk_char_lengths else 0.0
    median_chunk_length_chars = float(np.median(chunk_char_lengths)) if chunk_char_lengths else 0.0
    std_chunk_length_chars = float(np.std(chunk_char_lengths)) if chunk_char_lengths else 0.0
    min_chunk_length_chars = int(np.min(chunk_char_lengths)) if chunk_char_lengths else 0
    max_chunk_length_chars = int(np.max(chunk_char_lengths)) if chunk_char_lengths else 0
    avg_words_per_chunk = float(np.mean(chunk_word_counts)) if chunk_word_counts else 0.0

    # ── Assemble stats dict ─────────────────────────────────────────
    stats = {
        "doc_label": doc_label,
        "total_pages": total_pages,
        "total_characters": total_characters,
        "total_words": total_words,
        "total_sentences": total_sentences,
        "unique_words": unique_words,
        "type_token_ratio": round(type_token_ratio, 4),
        "avg_words_per_page": round(avg_words_per_page, 1),
        "avg_chars_per_page": round(avg_chars_per_page, 1),
        "avg_sentence_length": round(avg_sentence_length, 1),
        "total_chunks": total_chunks,
        "avg_chunk_length_chars": round(avg_chunk_length_chars, 1),
        "median_chunk_length_chars": round(median_chunk_length_chars, 1),
        "std_chunk_length_chars": round(std_chunk_length_chars, 1),
        "min_chunk_length_chars": min_chunk_length_chars,
        "max_chunk_length_chars": max_chunk_length_chars,
        "avg_words_per_chunk": round(avg_words_per_chunk, 1),
        # Lists kept for internal use / figures (excluded from CSV)
        "top30_no_stopwords": top30_no_stopwords,
        "top30_with_stopwords": top30_with_stopwords,
        "page_char_counts": page_char_counts,
        "chunk_char_lengths": chunk_char_lengths,
        "chunk_word_counts": chunk_word_counts,
        "sentence_word_counts": sentence_word_counts,
    }

    # ── Generate figures ────────────────────────────────────────────
    print("[text_stats] Generating figures ...")

    fig_paths = {
        "page_length_distribution": output_dir / "page_length_distribution.png",
        "chunk_length_distribution": output_dir / "chunk_length_distribution.png",
        "word_frequency_top30": output_dir / "word_frequency_top30.png",
        "sentence_length_distribution": output_dir / "sentence_length_distribution.png",
        "chunk_word_count_distribution": output_dir / "chunk_word_count_distribution.png",
    }
    if doc_label in NO_WORD_LISTS:
        del fig_paths["word_frequency_top30"]

    _fig_page_length_distribution(page_char_counts, fig_paths["page_length_distribution"])
    _fig_chunk_length_distribution(chunk_char_lengths, fig_paths["chunk_length_distribution"])
    if "word_frequency_top30" in fig_paths:
        _fig_word_frequency_top30(top30_no_stopwords, fig_paths["word_frequency_top30"])
    _fig_sentence_length_distribution(sentence_word_counts, fig_paths["sentence_length_distribution"])
    _fig_chunk_word_count_distribution(chunk_word_counts, fig_paths["chunk_word_count_distribution"])

    # Add figure references to printout if active
    if printout is not None:
        for name, path in fig_paths.items():
            printout.add_figure(str(path), name.replace("_", " ").title())

    # ── Save report and CSV ─────────────────────────────────────────
    report_md = _build_stats_report(doc_label, stats, output_dir)
    report_path = output_dir / "stats_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_md)
    print(f"[text_stats] Report saved: {report_path}")

    csv_path = output_dir / "stats_data.csv"
    _save_stats_csv(stats, csv_path)
    print(f"[text_stats] CSV saved: {csv_path}")

    # ── Print summary ───────────────────────────────────────────────
    section_header(f"Text Statistics Summary: {doc_label}")
    print(f"  Pages:       {total_pages}")
    print(f"  Characters:  {total_characters:,}")
    print(f"  Words:       {total_words:,}")
    print(f"  Sentences:   {total_sentences:,}")
    print(f"  Vocabulary:  {unique_words:,}")
    print(f"  TTR:         {type_token_ratio:.4f}")
    print(f"  Chunks:      {total_chunks}")
    print(f"  Figures:     {len(fig_paths)} saved to {output_dir}")
    print()

    return stats
