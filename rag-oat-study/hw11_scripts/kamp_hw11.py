# ======================================================================
# Author: Ryan Kamp
# Affiliation: Department of Computer Science, University of Cincinnati
# Location: Cincinnati, OH, USA
# GitHub: https://github.com/ryanjosephkamp
# Course: CS6078 Generative AI
# Assignment: Assignment 11 – Retrieval-Augmented Generation (RAG)
# Date: March 13, 2026
# kamp_hw11.py
# ======================================================================

"""
Main orchestrator for the RAG Parametric Sweep Study.
Coordinates PDF acquisition, text statistics, parametric sweeps,
comparative reporting, and printout capture.

Usage:
    python hw11_scripts/kamp_hw11.py                          # full run (all 3 docs)
    python hw11_scripts/kamp_hw11.py --new --quick --no-stats # minimal test
    python hw11_scripts/kamp_hw11.py --help                   # show options
"""

import argparse
import sys
import time
from pathlib import Path

# Ensure project root is on sys.path so hw11_scripts is importable
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from hw11_scripts.utils import (
    get_project_root,
    get_timestamp,
    print_header,
    section_header,
    setup_experiment_dir,
    setup_printout_dir,
    setup_text_stats_dir,
    PrintoutCapture,
)
from hw11_scripts.pdf_downloader import (
    download_original_pdf,
    get_new_pdf,
    download_random_pdf,
    get_document_label,
)
from hw11_scripts.text_stats import compute_text_stats
from hw11_scripts.rag_pipeline import (
    RAGPipeline,
    load_embedding_model,
    load_llm_pipeline,
)
from hw11_scripts.experiment_runner import (
    run_parametric_sweep,
    QUERIES,
    SWEEP_CONFIG,
    BASELINE_CONFIG,
    QUICK_SWEEP_CONFIG,
)
from hw11_scripts.report_generator import (
    generate_comparative_report,
    save_printout,
)


# ── CLI argument parser ────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    """Builds and returns the argument parser."""
    parser = argparse.ArgumentParser(
        description="RAG Parametric Sweep Study - CS6078 Assignment 11"
    )

    # Document selection (mutually inclusive — all selected by default)
    parser.add_argument(
        "--original", action="store_true",
        help="Use the original The-AI-Act.pdf",
    )
    parser.add_argument(
        "--new", action="store_true",
        help="Use the newer AIA-Trilogue-Coreper.pdf",
    )
    parser.add_argument(
        "--random", action="store_true",
        help="Use a randomly selected open-access legal-AI PDF",
    )

    # Stats control
    parser.add_argument(
        "--no-stats", action="store_true",
        help="Disable text statistics computation",
    )

    # Sweep control
    parser.add_argument(
        "--quick", action="store_true",
        help="Run a quick sweep with reduced parameter ranges",
    )

    # Custom parameters
    parser.add_argument(
        "--top-k", type=int, nargs="+",
        help="Custom top_k values to sweep (space-separated)",
    )
    parser.add_argument(
        "--chunk-sizes", type=int, nargs="+",
        help="Custom chunk_size values to sweep",
    )
    parser.add_argument(
        "--chunk-overlaps", type=int, nargs="+",
        help="Custom chunk_overlap values to sweep",
    )
    parser.add_argument(
        "--max-tokens", type=int, nargs="+",
        help="Custom max_new_tokens values to sweep",
    )
    parser.add_argument(
        "--queries", type=str, nargs="+",
        help="Custom queries (overrides default 3)",
    )

    return parser


# ── Document acquisition ───────────────────────────────────────────────

def _acquire_documents(args, project_root: Path) -> list:
    """
    Returns a list of (doc_label, pdf_path) tuples based on CLI flags.
    If none of --original, --new, --random are set, all three are enabled.
    """
    use_original = args.original
    use_new = args.new
    use_random = args.random

    # Default: if none specified, enable all
    if not (use_original or use_new or use_random):
        use_original = use_new = use_random = True

    texts_dir = project_root / "hw11_texts"
    texts_dir.mkdir(parents=True, exist_ok=True)
    documents = []

    if use_original:
        section_header("Acquiring Original PDF")
        pdf_path = download_original_pdf(texts_dir)
        documents.append((get_document_label(pdf_path), pdf_path))

    if use_new:
        section_header("Acquiring Newer PDF")
        pdf_path = get_new_pdf(project_root)
        documents.append((get_document_label(pdf_path), pdf_path))

    if use_random:
        section_header("Acquiring Random PDF")
        try:
            pdf_path = download_random_pdf(texts_dir)
            documents.append((get_document_label(pdf_path), pdf_path))
        except RuntimeError as e:
            print(f"[kamp_hw11] WARNING: {e}")
            print("[kamp_hw11] Continuing without the random document.")

    return documents


# ── Sweep config resolution ───────────────────────────────────────────

def _resolve_sweep_config(args) -> dict:
    """Returns the sweep config dict based on CLI flags."""
    if args.quick:
        config = dict(QUICK_SWEEP_CONFIG)
    else:
        config = dict(SWEEP_CONFIG)

    # Override with any user-specified custom values
    if args.top_k:
        config["top_k"] = sorted(args.top_k)
    if args.chunk_sizes:
        config["chunk_size"] = sorted(args.chunk_sizes)
    if args.chunk_overlaps:
        config["chunk_overlap"] = sorted(args.chunk_overlaps)
    if args.max_tokens:
        config["max_new_tokens"] = sorted(args.max_tokens)

    return config


def _resolve_queries(args) -> list:
    """Returns the list of queries based on CLI flags."""
    if args.queries:
        return args.queries
    return list(QUERIES)


# ── Main ───────────────────────────────────────────────────────────────

def main():
    """Main entry point for the RAG Parametric Sweep Study."""
    wall_start = time.perf_counter()

    # ── Parse arguments ─────────────────────────────────────────────
    parser = build_parser()
    args = parser.parse_args()

    project_root = get_project_root()

    # ── Print header and start capture ──────────────────────────────
    capture = PrintoutCapture()
    capture.start()
    print_header("kamp_hw11")

    timestamp = get_timestamp()
    sweep_config = _resolve_sweep_config(args)
    queries = _resolve_queries(args)
    config_label = "quick" if args.quick else "full"

    section_header("Configuration")
    print(f"  Timestamp:       {timestamp}")
    print(f"  Sweep mode:      {config_label}")
    print(f"  Stats enabled:   {not args.no_stats}")
    print(f"  Queries:         {len(queries)}")
    for p, v in sweep_config.items():
        print(f"  {p:18s} {v}")
    print()

    # ── Create experiment directory ─────────────────────────────────
    exp_dir = setup_experiment_dir(timestamp)
    print(f"  Experiment dir:  {exp_dir}")
    print()

    # ── Acquire documents ───────────────────────────────────────────
    documents = _acquire_documents(args, project_root)
    if not documents:
        print("[kamp_hw11] No documents available. Exiting.")
        capture.stop()
        return

    doc_labels = [label for label, _ in documents]
    print(f"\n  Documents to process: {doc_labels}\n")

    # ── Load models once ────────────────────────────────────────────
    section_header("Loading Models")
    embedding_model = load_embedding_model()
    llm_pipe = load_llm_pipeline()

    # ── Process each document ───────────────────────────────────────
    doc_results = {}   # doc_label -> DataFrame
    doc_metadata = {}  # doc_label -> metadata dict

    for doc_label, pdf_path in documents:
        section_header(f"Processing: {doc_label}")

        # ── Text statistics ─────────────────────────────────────────
        if not args.no_stats:
            section_header(f"Text Statistics: {doc_label}")
            stats_dir = setup_text_stats_dir(doc_label)
            stats = compute_text_stats(pdf_path, stats_dir, printout=capture)
            print(f"  Stats saved to: {stats_dir}")
            print()

        # ── Per-document experiment subdirectory ────────────────────
        doc_exp_dir = exp_dir / doc_label
        doc_exp_dir.mkdir(parents=True, exist_ok=True)

        # ── Collect baseline metadata ───────────────────────────────
        section_header(f"Baseline Pipeline: {doc_label}")
        baseline_pipe = RAGPipeline(
            pdf_path,
            chunk_size=BASELINE_CONFIG["chunk_size"],
            chunk_overlap=BASELINE_CONFIG["chunk_overlap"],
            embedding_model=embedding_model,
            llm_pipeline=llm_pipe,
        )

        baseline_answers = {}
        for q in queries:
            result = baseline_pipe.query(
                q,
                top_k=BASELINE_CONFIG["top_k"],
                max_new_tokens=BASELINE_CONFIG["max_new_tokens"],
            )
            baseline_answers[q] = result["answer"]
            print(f"\n  Q: {q}")
            print(f"  A: {result['answer'][:200]}...")

        doc_metadata[doc_label] = {
            "num_pages": baseline_pipe.num_pages,
            "num_chunks": baseline_pipe.num_chunks,
            "embedding_shape": baseline_pipe.embedding_shape,
            "baseline_answers": baseline_answers,
        }

        # ── Parametric sweep ────────────────────────────────────────
        df = run_parametric_sweep(
            pdf_path=pdf_path,
            doc_label=doc_label,
            output_dir=doc_exp_dir,
            sweep_config=sweep_config,
            baseline_config=BASELINE_CONFIG,
            queries=queries,
            embedding_model=embedding_model,
            llm_pipeline=llm_pipe,
            printout=capture,
        )
        doc_results[doc_label] = df

    # ── Comparative report (if multiple documents) ──────────────────
    if len(doc_results) > 1:
        section_header("Generating Comparative Report")
        generate_comparative_report(
            experiment_dir=exp_dir,
            doc_results=doc_results,
            doc_metadata=doc_metadata,
            queries=queries,
            printout=capture,
        )

    # ── Stop capture and save printout ──────────────────────────────
    capture.stop()

    printout_dir = setup_printout_dir()
    save_printout(
        printout=capture,
        printout_dir=printout_dir,
        timestamp=timestamp,
        doc_labels=doc_labels,
        config_summary=config_label,
    )

    # ── Final summary ───────────────────────────────────────────────
    wall_elapsed = time.perf_counter() - wall_start
    print()
    section_header("Run Complete")
    print(f"  Experiment dir:  {exp_dir}")
    print(f"  Documents:       {doc_labels}")
    print(f"  Total runtime:   {wall_elapsed:.1f} seconds")
    print(f"  Printouts:       {printout_dir}")
    print()


if __name__ == "__main__":
    main()
