from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from codomax_shared.llm import GroqClient, LLMError, OllamaClient, estimate_tokens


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


def test_groq_requires_api_key_and_preserves_model_selection():
    with pytest.raises(LLMError, match="GROQ_API_KEY is missing"):
        GroqClient("")
    client = GroqClient("test-key", model="openai/gpt-oss-120b")
    assert client.provider == "groq"
    assert client.model == "openai/gpt-oss-120b"


def test_groq_http_errors_redact_api_key(monkeypatch):
    import io
    import urllib.error

    key = "test-secret-value"
    client = GroqClient(key)
    error = urllib.error.HTTPError(
        client.BASE_URL + "/chat/completions",
        401,
        "Unauthorized",
        {},
        io.BytesIO(f'{{"error":"{key}"}}'.encode()),
    )
    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: (_ for _ in ()).throw(error))

    with pytest.raises(LLMError) as raised:
        client.chat([{"role": "user", "content": "hello"}])

    assert key not in str(raised.value)
    assert "[redacted]" in str(raised.value)
