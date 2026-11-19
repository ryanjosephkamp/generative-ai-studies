# ======================================================================
# Author: Ryan Kamp
# Affiliation: Department of Computer Science, University of Cincinnati
# Location: Cincinnati, OH, USA
# GitHub: https://github.com/ryanjosephkamp
# Course: CS6078 Generative AI
# Assignment: Assignment 11 – Retrieval-Augmented Generation (RAG)
# Date: March 13, 2026
# pdf_downloader.py
# ======================================================================

"""
Handles acquisition of PDF documents for the RAG pipeline:
  - Original AI Act PDF (downloaded from URL)
  - Newer AIA-Trilogue-Coreper PDF (local file)
  - Random open-access legal-AI-related PDF (from curated pool)
"""

import random
from pathlib import Path

import requests
from tqdm import tqdm


# ── Curated pool of open-access legal-AI PDFs ──────────────────────────

RANDOM_PDF_POOL = [
    {
        "url": "https://arxiv.org/pdf/2105.13562.pdf",
        "filename": "EU_AI_Act_Analysis_arxiv_2105.13562.pdf",
        "description": "The EU Artificial Intelligence Act - Analysis",
    },
    {
        "url": "https://arxiv.org/pdf/2206.13404.pdf",
        "filename": "AI_Regulation_Survey_arxiv_2206.13404.pdf",
        "description": "AI Regulation Survey",
    },
    {
        "url": "https://arxiv.org/pdf/2306.12500.pdf",
        "filename": "Governing_AI_Safety_arxiv_2306.12500.pdf",
        "description": "Governing AI Safety",
    },
    {
        "url": "https://arxiv.org/pdf/2307.03718.pdf",
        "filename": "AI_Act_Risk_Classification_arxiv_2307.03718.pdf",
        "description": "AI Act Risk Classification",
    },
    {
        "url": "https://arxiv.org/pdf/2310.13625.pdf",
        "filename": "Foundation_Models_EU_AI_Act_arxiv_2310.13625.pdf",
        "description": "Foundation Models and the EU AI Act",
    },
]

ORIGINAL_PDF_URL = (
    "https://artificialintelligenceact.eu/wp-content/uploads/2021/08/The-AI-Act.pdf"
)
ORIGINAL_PDF_FILENAME = "The-AI-Act.pdf"


# ── Download helpers ────────────────────────────────────────────────────

def _download_file(url: str, dest_path: Path, description: str = "Downloading") -> Path:
    """
    Downloads a file from *url* to *dest_path* with a tqdm progress bar.
    Returns the destination path on success.
    Raises requests.HTTPError on failure.
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()

    total_size = int(response.headers.get("content-length", 0))

    with open(dest_path, "wb") as f, tqdm(
        total=total_size,
        unit="B",
        unit_scale=True,
        desc=description,
        ncols=80,
    ) as progress_bar:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
            progress_bar.update(len(chunk))

    return dest_path


# ── Public API ──────────────────────────────────────────────────────────

def download_original_pdf(dest_dir: Path) -> Path:
    """
    Downloads 'The-AI-Act.pdf' from the official URL.
    Skips download if the file already exists in *dest_dir*.
    Returns the path to the file.
    """
    dest_dir = Path(dest_dir)
    dest_path = dest_dir / ORIGINAL_PDF_FILENAME

    if dest_path.exists():
        print(f"[pdf_downloader] '{ORIGINAL_PDF_FILENAME}' already exists — skipping download.")
        return dest_path

    print(f"[pdf_downloader] Downloading '{ORIGINAL_PDF_FILENAME}' ...")
    _download_file(ORIGINAL_PDF_URL, dest_path, description=ORIGINAL_PDF_FILENAME)
    print(f"[pdf_downloader] Saved to {dest_path}")
    return dest_path


def get_new_pdf(project_root: Path) -> Path:
    """
    Returns the path to hw11_texts/AIA-Trilogue-Coreper.pdf.
    Raises FileNotFoundError if the file does not exist.
    """
    pdf_path = Path(project_root) / "hw11_texts" / "AIA-Trilogue-Coreper.pdf"
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"Expected newer PDF at {pdf_path} but file was not found."
        )
    print(f"[pdf_downloader] Using local PDF: {pdf_path.name}")
    return pdf_path


def download_random_pdf(dest_dir: Path) -> Path:
    """
    Downloads a random open-access legal-AI-related PDF from a curated pool.
    Skips PDFs that have already been downloaded to *dest_dir*.
    Tries each candidate in shuffled order until one succeeds.
    Returns the path to the downloaded file.
    Raises RuntimeError if all candidates fail.
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Shuffle pool so selection is random
    pool = list(RANDOM_PDF_POOL)
    random.shuffle(pool)

    # Try candidates that are not already present
    for entry in pool:
        dest_path = dest_dir / entry["filename"]
        if dest_path.exists():
            # Already downloaded in a previous run — still counts as a valid choice
            print(
                f"[pdf_downloader] Random PDF '{entry['filename']}' already exists "
                f"— reusing."
            )
            return dest_path

    # None are already downloaded — try downloading in shuffled order
    for entry in pool:
        dest_path = dest_dir / entry["filename"]
        print(
            f"[pdf_downloader] Attempting random PDF: {entry['description']} ..."
        )
        try:
            _download_file(entry["url"], dest_path, description=entry["filename"])
            print(f"[pdf_downloader] Saved to {dest_path}")
            return dest_path
        except (requests.RequestException, OSError) as exc:
            print(f"[pdf_downloader] Failed ({exc}). Trying next candidate ...")
            # Clean up partial file if any
            if dest_path.exists():
                dest_path.unlink()

    raise RuntimeError(
        "All random PDF candidates failed to download. "
        "Check your internet connection and try again."
    )


def get_document_label(pdf_path: Path) -> str:
    """
    Returns a clean label for the document (stem of filename).
    E.g., 'The-AI-Act' for 'The-AI-Act.pdf'.
    """
    return Path(pdf_path).stem
