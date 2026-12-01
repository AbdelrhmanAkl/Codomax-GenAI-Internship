"""Semantic embeddings from a local Ollama embedding model."""

from __future__ import annotations

import json
import math
import os
import urllib.error
import urllib.request
from typing import Sequence


class EmbeddingError(RuntimeError):
    """Raised when local semantic embeddings cannot be generated."""


class OllamaEmbeddingClient:
    """Generate genuine pretrained semantic vectors through Ollama's /api/embed."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: int = 120,
        batch_size: int = 32,
    ):
        if batch_size < 1:
            raise ValueError("Embedding batch_size must be positive.")
        self.base_url = (base_url or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.model = model or os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
        self.timeout = timeout
        self.batch_size = batch_size
        self.dimensions: int | None = None

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Embedding inputs must be non-empty strings.")
        if len(texts) > self.batch_size:
            vectors: list[list[float]] = []
            for start in range(0, len(texts), self.batch_size):
                vectors.extend(self.embed(texts[start : start + self.batch_size]))
            return vectors
        payload = json.dumps({"model": self.model, "input": list(texts)}).encode("utf-8")
        request = urllib.request.Request(
            self.base_url + "/api/embed",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise EmbeddingError(
                f"Ollama embedding model '{self.model}' returned HTTP {exc.code}: {exc.reason}. "
                f"Install it with `ollama pull {self.model}`."
            ) from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise EmbeddingError(f"Could not generate embeddings from Ollama at {self.base_url}: {exc}") from exc
        vectors = result.get("embeddings") if isinstance(result, dict) else None
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise EmbeddingError("Ollama returned an unexpected number of embedding vectors.")
        checked: list[list[float]] = []
        dimensions: int | None = None
        for vector in vectors:
            if not isinstance(vector, list) or not vector:
                raise EmbeddingError("Ollama returned an empty or malformed embedding vector.")
            if any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in vector):
                raise EmbeddingError("Ollama returned non-finite embedding values.")
            if dimensions is not None and len(vector) != dimensions:
                raise EmbeddingError("Ollama returned embedding vectors with inconsistent dimensions.")
            dimensions = len(vector)
            checked.append([float(value) for value in vector])
        if self.dimensions is not None and dimensions != self.dimensions:
            raise EmbeddingError(
                f"Embedding dimensions changed from {self.dimensions} to {dimensions} for model '{self.model}'."
            )
        self.dimensions = dimensions
        return checked

