"""Dependency-light document extraction, chunking, and local vector retrieval."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from typing import Protocol

from .embeddings import OllamaEmbeddingClient


class EmbeddingClient(Protocol):
    model: str
    dimensions: int | None
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class DocumentChunk:
    text: str
    source: str
    page: int | None = None


def extract_file(name: str, content: bytes) -> list[DocumentChunk]:
    """Extract page-aware PDF or UTF-8 text content."""
    suffix = Path(name).suffix.lower()
    if suffix == ".txt":
        text = content.decode("utf-8-sig", errors="replace").strip()
        return [DocumentChunk(text, Path(name).name)] if text else []
    if suffix == ".pdf":
        try:
            import pymupdf
        except ImportError as exc:
            raise RuntimeError("PDF support requires PyMuPDF; install the project requirements.") from exc
        pages = []
        with pymupdf.open(stream=content, filetype="pdf") as pdf:
            for page_number, page in enumerate(pdf, start=1):
                text = page.get_text().strip()
                if text:
                    pages.append(DocumentChunk(text, Path(name).name, page_number))
        return pages
    raise ValueError("Unsupported file type. Upload a PDF or TXT file.")


def chunk_documents(
    documents: Iterable[DocumentChunk], chunk_size: int = 180, overlap: int = 30
) -> list[DocumentChunk]:
    """Split text by words while preserving filename and PDF page metadata."""
    if chunk_size < 1 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be positive and overlap must be between 0 and chunk_size.")
    chunks: list[DocumentChunk] = []
    for document in documents:
        words = document.text.split()
        step = chunk_size - overlap
        start = 0
        while start < len(words):
            text = " ".join(words[start : start + chunk_size]).strip()
            if text:
                chunks.append(DocumentChunk(text, document.source, document.page))
            if start + chunk_size >= len(words):
                break
            start += step
    return chunks


def retrieve(
    query: str,
    chunks: list[DocumentChunk],
    top_k: int = 4,
    *,
    embedding_client: EmbeddingClient | None = None,
    embeddings: Sequence[Sequence[float]] | None = None,
) -> list[tuple[DocumentChunk, float]]:
    """Return cosine-ranked pretrained semantic matches from the local embedding model."""
    if top_k < 1:
        raise ValueError("top_k must be at least one.")
    if not query.strip():
        return []
    if not chunks:
        return []
    client = embedding_client or OllamaEmbeddingClient()
    chunk_vectors = list(embeddings) if embeddings is not None else client.embed([chunk.text for chunk in chunks])
    if len(chunk_vectors) != len(chunks):
        raise ValueError("One embedding vector is required for every document chunk.")
    query_vector = client.embed([query])[0]
    if any(len(vector) != len(query_vector) for vector in chunk_vectors):
        raise ValueError("Query and document embedding dimensions do not match.")
    ranked = [
        (chunk, max(0.0, _cosine(query_vector, vector)))
        for chunk, vector in zip(chunks, chunk_vectors)
    ]
    return sorted(ranked, key=lambda item: item[1], reverse=True)[:top_k]


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    return numerator / (left_norm * right_norm) if left_norm and right_norm else 0.0


def format_sources(results: list[tuple[DocumentChunk, float]]) -> str:
    return "\n".join(
        f"- {chunk.source}" + (f", page {chunk.page}" if chunk.page is not None else "")
        for chunk, _score in results
    )
