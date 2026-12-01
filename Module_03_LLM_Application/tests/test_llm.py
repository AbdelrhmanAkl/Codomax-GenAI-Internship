from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from codomax_shared.llm import LLMError, OllamaClient, estimate_tokens


def test_token_estimate_handles_empty_and_nonempty_text():
    assert estimate_tokens("") == 0
    assert estimate_tokens("hello world") >= 1


def test_chat_rejects_empty_or_unknown_role_messages():
    client = OllamaClient()
    with pytest.raises(ValueError):
        client.chat([])
    with pytest.raises(ValueError):
        client.chat([{"role": "tool", "content": "not accepted"}])


def test_unavailable_ollama_is_reported():
    client = OllamaClient(base_url="http://127.0.0.1:1", timeout=1)
    with pytest.raises(LLMError, match="Could not reach Ollama"):
        client.available_models()


def test_chat_disables_thinking_and_rejects_empty_response(monkeypatch):
    client = OllamaClient()
    captured = {}

    def fake_request(path, payload=None):
        captured.update(payload)
        return {"message": {"content": "ready"}, "model": "test"}

    monkeypatch.setattr(client, "_request", fake_request)
    assert client.chat([{"role": "user", "content": "test"}])["content"] == "ready"
    assert captured["think"] is False

    monkeypatch.setattr(client, "_request", lambda path, payload=None: {"message": {"content": ""}})
    with pytest.raises(LLMError, match="no assistant message"):
        client.chat([{"role": "user", "content": "test"}])


def test_available_models_excludes_embedding_only_models(monkeypatch):
    client = OllamaClient()
    monkeypatch.setattr(
        client,
        "_request",
        lambda path: {
            "models": [
                {"name": "qwen3:8b", "capabilities": ["completion", "tools"]},
                {"name": "nomic-embed-text:latest", "capabilities": ["embedding"]},
                {"name": "legacy:latest"},
            ]
        },
    )
    assert client.available_models() == ["qwen3:8b", "legacy:latest"]
