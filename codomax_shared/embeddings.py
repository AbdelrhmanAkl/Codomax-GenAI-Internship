"""Semantic embedding clients for Ollama and FastEmbed/ONNX."""

from __future__ import annotations

import json
import math
import os
import urllib.error
import urllib.request
from functools import lru_cache
from typing import Sequence


class EmbeddingError(RuntimeError):
    """Raised when semantic embeddings cannot be generated."""


FASTEMBED_MULTILINGUAL_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
FASTEMBED_MULTILINGUAL_DIMENSIONS = 384


@lru_cache(maxsize=2)
def _load_fastembed_model(model_name: str, cache_dir: str | None = None):
    """Load and cache one FastEmbed model process-wide."""
    try:
        from fastembed import TextEmbedding
    except ImportError as exc:
        raise EmbeddingError(
            "FastEmbed is not installed. Install the project requirements to use Cloud embeddings."
        ) from exc

    try:
        supported = {
            item["model"]: item
            for item in TextEmbedding.list_supported_models()
            if isinstance(item, dict) and item.get("model")
        }
        if model_name not in supported:
            raise EmbeddingError(
                f"FastEmbed model '{model_name}' is not supported by the installed FastEmbed registry."
            )
        declared_dimensions = supported[model_name].get("dim")
        model = (
            TextEmbedding(model_name=model_name, cache_dir=cache_dir)
            if cache_dir
            else TextEmbedding(model_name=model_name)
        )
        return model, declared_dimensions
    except EmbeddingError:
        raise
    except Exception as exc:
        raise EmbeddingError(
            f"Could not download or initialize FastEmbed model '{model_name}'. "
            "Check network access and available disk space."
        ) from exc


class FastEmbedEmbeddingClient:
    """Generate pretrained CPU/ONNX semantic vectors with FastEmbed."""

    def __init__(
        self,
        model: str = FASTEMBED_MULTILINGUAL_MODEL,
        cache_dir: str | None = None,
    ):
        self.model = model
        self.cache_dir = cache_dir
        self.dimensions: int | None = None
        self._model = None

    def _get_model(self):
        if self._model is None:
            try:
                model, declared_dimensions = _load_fastembed_model(
                    self.model,
                    self.cache_dir,
                )
            except EmbeddingError:
                raise
            self._model = model
            if isinstance(declared_dimensions, int) and declared_dimensions > 0:
                self.dimensions = declared_dimensions
        return self._model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Embedding inputs must be non-empty strings.")

        model = self._get_model()
        try:
            vectors = list(model.embed(list(texts)))
        except Exception as exc:
            raise EmbeddingError(
                f"FastEmbed inference failed for model '{self.model}'."
            ) from exc

        if len(vectors) != len(texts):
            raise EmbeddingError(
                f"FastEmbed returned {len(vectors)} vectors for {len(texts)} inputs."
            )

        checked: list[list[float]] = []
        inferred_dimensions: int | None = None
        for vector in vectors:
            values = vector.tolist() if hasattr(vector, "tolist") else list(vector)
            if not values:
                raise EmbeddingError("FastEmbed returned an empty embedding vector.")
            if any(
                not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                for value in values
            ):
                raise EmbeddingError("FastEmbed returned non-finite embedding values.")
            current_dimensions = len(values)
            if inferred_dimensions is not None and current_dimensions != inferred_dimensions:
                raise EmbeddingError("FastEmbed returned vectors with inconsistent dimensions.")
            inferred_dimensions = current_dimensions
            checked.append([float(value) for value in values])

        if self.dimensions is not None and inferred_dimensions != self.dimensions:
            raise EmbeddingError(
                f"FastEmbed dimensions changed from {self.dimensions} to {inferred_dimensions} "
                f"for model '{self.model}'."
            )
        self.dimensions = inferred_dimensions
        return checked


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

