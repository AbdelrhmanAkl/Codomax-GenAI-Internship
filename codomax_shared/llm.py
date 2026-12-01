
"""LLM clients for local Ollama and hosted Groq models."""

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
    """Raised when a configured language model cannot be used."""


def estimate_tokens(text: str) -> int:
    """Estimate tokens without claiming model-specific tokenizer accuracy."""
    if not text.strip():
        return 0

    return max(
        1,
        (len(re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)) * 4 + 2) // 3,
    )


class OllamaClient:
    """Synchronous client for Ollama's local HTTP API."""
    provider = "ollama"

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: int = 120,
    ):
        self.base_url = (
            base_url or os.getenv("OLLAMA_HOST", "http://localhost:11434")
        ).rstrip("/")
        self.model = model or os.getenv("OLLAMA_MODEL", "qwen3:8b")
        self.timeout = timeout

    def _request(
        self,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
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
            raise LLMError(
                f"Could not reach Ollama at {self.base_url}: {exc}"
            ) from exc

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
            not isinstance(m, dict)
            or m.get("role") not in {"system", "user", "assistant", "tool"}
            or not isinstance(m.get("content", ""), str)
            or (m.get("role") == "tool" and not tools)
            for m in messages
        ):
            raise ValueError(
                "Provide messages with system, user, assistant, or tool roles."
            )

        chosen_model = model or self.model

        payload = {
            "model": chosen_model,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": {
                "temperature": temperature,
                "num_predict": num_predict,
            },
        }

        if tools:
            payload["tools"] = tools

        try:
            result = self._request("/api/chat", payload)

        except LLMError as exc:
            raise LLMError(
                f"Model '{chosen_model}' could not answer. "
                f"Check Ollama and the model name. {exc}"
            ) from exc

        message = result.get("message", {})

        if not isinstance(message, dict) or not isinstance(
            message.get("content", ""), str
        ):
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


class GroqClient:
    """OpenAI-compatible client for Groq-hosted language models."""
    provider = "groq"

    BASE_URL = "https://api.groq.com/openai/v1"
    USER_AGENT = "Codomax-GenAI-Internship/1.0"

    GPT_OSS_MODELS = {
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
    }

    def __init__(
        self,
        api_key: str,
        timeout: int = 60,
        model: str | None = None,
    ):
        if not api_key or not api_key.strip():
            raise LLMError("GROQ_API_KEY is missing.")

        self.api_key = api_key.strip()
        self.timeout = timeout
        self.model = model or "openai/gpt-oss-20b"

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float = 0.2,
        num_predict: int = 512,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        allowed_roles = {"system", "user", "assistant", "tool"}

        if not messages or any(
            not isinstance(message, dict)
            or message.get("role") not in allowed_roles
            or not isinstance(message.get("content", ""), str)
            for message in messages
        ):
            raise ValueError(
                "Provide messages with system, user, assistant, or tool roles."
            )

        chosen_model = model or self.model
        payload = {
            "model": chosen_model,
            "messages": messages,
            "temperature": temperature,
            "max_completion_tokens": num_predict,
            "stream": False,
        }

        # GPT-OSS supports a separate reasoning field.
        # Disable its inclusion so the application receives the final answer.
        if chosen_model in self.GPT_OSS_MODELS:
            payload["include_reasoning"] = False
            payload["reasoning_effort"] = "low"

        if tools:
            payload["tools"] = tools

        request = urllib.request.Request(
            f"{self.BASE_URL}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": self.USER_AGENT,
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(
                request,
                timeout=self.timeout,
            ) as response:
                result = json.loads(response.read().decode("utf-8"))

        except urllib.error.HTTPError as exc:
            details = exc.read().decode("utf-8", errors="replace")
            details = details.replace(self.api_key, "[redacted]")
            raise LLMError(
                f"Groq API error ({exc.code}): {details}"
            ) from exc

        except (
            urllib.error.URLError,
            TimeoutError,
            json.JSONDecodeError,
        ) as exc:
            raise LLMError(f"Could not reach Groq API: {exc}") from exc

        if not isinstance(result, dict):
            raise LLMError("Groq returned an unexpected response.")

        choices = result.get("choices", [])

        if not isinstance(choices, list) or not choices:
            raise LLMError("Groq returned no completion choices.")

        choice = choices[0]

        if not isinstance(choice, dict):
            raise LLMError("Groq returned an invalid completion choice.")

        message = choice.get("message", {})

        if not isinstance(message, dict):
            raise LLMError("Groq returned an invalid assistant message.")

        content = message.get("content")
        tool_calls = message.get("tool_calls") or []

        if content is None:
            content = ""

        if not isinstance(content, str) or not isinstance(tool_calls, list):
            raise LLMError("Groq returned malformed message content.")

        content = content.strip()
        raw_message = dict(message)
        raw_message["content"] = content

        if not content and not tool_calls:
            finish_reason = choice.get("finish_reason", "unknown")
            reasoning = message.get("reasoning")

            if reasoning:
                detail = (
                    "The model returned reasoning but no final answer. "
                    "Try reducing the prompt length or selecting another model."
                )
            else:
                detail = (
                    "The model returned no text or tool calls. "
                    "Try again or select another model."
                )

            raise LLMError(
                f"Groq returned an empty assistant response "
                f"(finish_reason: {finish_reason}). {detail}"
            )

        usage = result.get("usage") or {}

        if not isinstance(usage, dict):
            usage = {}

        return {
            "content": content,
            "tool_calls": tool_calls,
            "raw_message": raw_message,
            "model": result.get("model", chosen_model),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "cost_usd": None,
            "duration_ns": 0,
        }
