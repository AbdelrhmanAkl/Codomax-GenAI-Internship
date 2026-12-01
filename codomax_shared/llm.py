"""Small Ollama client with explicit failures and a zero-cost token estimate."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)


class LLMError(RuntimeError):
    """Raised when the configured local model cannot be used."""


def estimate_tokens(text: str) -> int:
    """Estimate tokens without claiming model-specific tokenizer accuracy."""
    if not text.strip():
        return 0
    return max(1, (len(re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)) * 4 + 2) // 3)


class OllamaClient:
    """Minimal synchronous client for Ollama's local HTTP API."""

    def __init__(self, base_url: str | None = None, model: str | None = None, timeout: int = 120):
        self.base_url = (base_url or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.model = model or os.getenv("OLLAMA_MODEL", "qwen3:8b")
        self.timeout = timeout

    def _request(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST" if data is not None else "GET",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise LLMError(f"Could not reach Ollama at {self.base_url}: {exc}") from exc
        if not isinstance(result, dict):
            raise LLMError("Ollama returned an unexpected response.")
        return result

    def available_models(self) -> list[str]:
        result = self._request("/api/tags")
        available = []
        for item in result.get("models", []):
            if not isinstance(item, dict) or not item.get("name"):
                continue
            capabilities = item.get("capabilities")
            if (
                isinstance(capabilities, list)
                and "embedding" in capabilities
                and not {"completion", "tools"}.intersection(capabilities)
            ):
                continue
            available.append(item["name"])
        return available

    def is_available(self) -> bool:
        try:
            return bool(self.available_models())
        except LLMError:
            return False

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float = 0.2,
        num_predict: int = 512,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if not messages or any(
            m.get("role") not in {"system", "user", "assistant", "tool"}
            or not isinstance(m.get("content", ""), str)
            or (m.get("role") == "tool" and not tools)
            for m in messages
        ):
            raise ValueError("Provide messages with system, user, assistant, or tool roles.")
        chosen_model = model or self.model
        payload = {
            "model": chosen_model,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": {"temperature": temperature, "num_predict": num_predict},
        }
        if tools:
            payload["tools"] = tools
        try:
            result = self._request("/api/chat", payload)
        except LLMError as exc:
            raise LLMError(f"Model '{chosen_model}' could not answer. Check Ollama and the model name. {exc}") from exc
        message = result.get("message", {})
        if not isinstance(message, dict) or not isinstance(message.get("content", ""), str):
            raise LLMError("Ollama returned no assistant message.")
        tool_calls = message.get("tool_calls", [])
        if not isinstance(tool_calls, list):
            raise LLMError("Ollama returned malformed tool calls.")
        if not message["content"].strip() and not tool_calls:
            raise LLMError("Ollama returned no assistant message.")
        return {
            "content": message["content"].strip(),
            "tool_calls": tool_calls,
            "raw_message": message,
            "model": result.get("model", chosen_model),
            "prompt_tokens": result.get("prompt_eval_count", 0),
            "completion_tokens": result.get("eval_count", 0),
            "cost_usd": 0.0,
            "duration_ns": result.get("total_duration", 0),
        }
