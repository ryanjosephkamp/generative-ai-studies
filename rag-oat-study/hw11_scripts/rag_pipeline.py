# ======================================================================
# Author: Ryan Kamp
# Affiliation: Department of Computer Science, University of Cincinnati
# Location: Cincinnati, OH, USA
# GitHub: https://github.com/ryanjosephkamp
# Course: CS6078 Generative AI
# Assignment: Assignment 11 – Retrieval-Augmented Generation (RAG)
# Date: March 13, 2026
# rag_pipeline.py
# ======================================================================

"""
Parameterized RAG pipeline — the core engine.  This is a generalized,
parameterized version of GA14A.py that supports arbitrary chunk sizes,
overlap, top_k, max_new_tokens, and pre-loaded models for efficient
parametric sweeps.
"""

import time
from pathlib import Path

import torch
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer, util as st_util
from transformers import pipeline as hf_pipeline


# ── Model caching ──────────────────────────────────────────────────────

def load_embedding_model(model_name="BAAI/bge-small-en-v1.5", device=None):
    """Load and return the embedding model. Call once, reuse across pipelines."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[rag_pipeline] Loading embedding model: {model_name} (device={device})")
    model = SentenceTransformer(model_name, device=device)
    return model


def load_llm_pipeline(model_name="HuggingFaceTB/SmolLM-135M-Instruct", device=None):
    """Load and return the text-generation pipeline. Call once, reuse across pipelines."""
    if device is None:
        device = 0 if torch.cuda.is_available() else -1
    print(f"[rag_pipeline] Loading LLM pipeline: {model_name}")
    generator = hf_pipeline(
        "text-generation",
        model=model_name,
        device=device,
    )
    return generator


# ── RAG Pipeline ───────────────────────────────────────────────────────

class RAGPipeline:
    """
    Parameterized RAG pipeline that replicates GA14A.py behavior when
    called with default parameters, and supports arbitrary parameter
    combinations for parametric sweeps.
    """

    SYSTEM_PROMPT = (
        "You are a friendly assistant that answers questions about the AI Act. "
        "If the user is not making a question, you can ask for clarification"
    )

    def __init__(
        self,
        pdf_path: Path,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        embedding_model_name: str = "BAAI/bge-small-en-v1.5",
        llm_model_name: str = "HuggingFaceTB/SmolLM-135M-Instruct",
        device=None,
        embedding_model: SentenceTransformer = None,
        llm_pipeline=None,
    ):
        """
        Initializes the pipeline: loads PDF, chunks, embeds.

        Parameters
        ----------
        pdf_path : Path
            Path to the PDF document.
        chunk_size : int
            Character-level chunk size for the text splitter.
        chunk_overlap : int
            Character-level overlap between consecutive chunks.
        embedding_model_name : str
            HuggingFace model name for sentence embeddings.
        llm_model_name : str
            HuggingFace model name for text generation.
        device : str or None
            Device for models. Auto-detected if None.
        embedding_model : SentenceTransformer or None
            Pre-loaded embedding model (avoids reloading).
        llm_pipeline : transformers.Pipeline or None
            Pre-loaded text-generation pipeline (avoids reloading).
        """
        self._pdf_path = Path(pdf_path)
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap

        if device is None:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._device = device

        # ── Load PDF ────────────────────────────────────────────────
        print(f"[rag_pipeline] Loading PDF: {self._pdf_path.name}")
        loader = PyPDFLoader(str(self._pdf_path))
        self._docs = loader.load()
        self._num_pages = len(self._docs)
        print(f"[rag_pipeline]   Pages: {self._num_pages}")

        # ── Chunk ───────────────────────────────────────────────────
        print(f"[rag_pipeline] Chunking (size={chunk_size}, overlap={chunk_overlap})")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        chunks = text_splitter.split_documents(self._docs)
        self._chunked_text = [chunk.page_content for chunk in chunks]
        self._num_chunks = len(self._chunked_text)
        print(f"[rag_pipeline]   Chunks: {self._num_chunks}")

        # ── Embedding model ─────────────────────────────────────────
        if embedding_model is not None:
            self._embed_model = embedding_model
        else:
            self._embed_model = load_embedding_model(embedding_model_name, self._device)

        # ── Embed chunks ────────────────────────────────────────────
        print(f"[rag_pipeline] Embedding {self._num_chunks} chunks ...")
        self._chunk_embeddings = self._embed_model.encode(
            self._chunked_text, convert_to_tensor=True
        )
        self._embedding_shape = tuple(self._chunk_embeddings.shape)
        print(f"[rag_pipeline]   Embedding shape: {self._embedding_shape}")

        # ── LLM pipeline ────────────────────────────────────────────
        if llm_pipeline is not None:
            self._generator = llm_pipeline
        else:
            self._generator = load_llm_pipeline(llm_model_name, self._device)

    # ── Properties ──────────────────────────────────────────────────

    @property
    def num_chunks(self) -> int:
        return self._num_chunks

    @property
    def num_pages(self) -> int:
        return self._num_pages

    @property
    def embedding_shape(self) -> tuple:
        return self._embedding_shape

    # ── Query ───────────────────────────────────────────────────────

    def query(
        self,
        query_text: str,
        top_k: int = 2,
        max_new_tokens: int = 300,
    ) -> dict:
        """
        Runs a single RAG query.

        Returns a dict with all parameters, the generated answer,
        retrieved context, similarity scores, and timing information.
        """
        # ── Retrieval ───────────────────────────────────────────────
        t0_retrieval = time.perf_counter()

        query_embedding = self._embed_model.encode(
            query_text, convert_to_tensor=True
        )
        similarities = st_util.pytorch_cos_sim(
            query_embedding, self._chunk_embeddings
        )

        # Clamp top_k to avoid requesting more chunks than exist
        effective_top_k = min(top_k, self._num_chunks)
        top_k_result = similarities[0].topk(effective_top_k)
        top_k_indices = top_k_result.indices
        top_k_scores = top_k_result.values

        context_chunks = [self._chunked_text[i] for i in top_k_indices]
        chunk_indices = top_k_indices.tolist()
        similarity_scores = top_k_scores.tolist()

        retrieval_time = time.perf_counter() - t0_retrieval

        # ── Generation ──────────────────────────────────────────────
        t0_generation = time.perf_counter()

        context = "\n".join(context_chunks)
        prompt = f"Context:\n{context}\n\nQuestion: {query_text}\nAnswer:"

        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]

        response = self._generator(messages, max_new_tokens=max_new_tokens)
        answer = response[0]["generated_text"][2]["content"]

        generation_time = time.perf_counter() - t0_generation

        # ── Assemble result ─────────────────────────────────────────
        answer_words = answer.split()

        return {
            "query": query_text,
            "top_k": top_k,
            "chunk_size": self._chunk_size,
            "chunk_overlap": self._chunk_overlap,
            "max_new_tokens": max_new_tokens,
            "answer": answer,
            "context_chunks": context_chunks,
            "chunk_indices": chunk_indices,
            "similarity_scores": similarity_scores,
            "num_total_chunks": self._num_chunks,
            "num_pages": self._num_pages,
            "generation_time_sec": round(generation_time, 4),
            "retrieval_time_sec": round(retrieval_time, 4),
            "answer_length_chars": len(answer),
            "answer_length_words": len(answer_words),
        }
