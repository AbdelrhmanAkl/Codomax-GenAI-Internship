from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from codomax_shared.agent import Agent, TOOL_SCHEMAS, dispatch_tool_call
from codomax_shared.llm import GroqClient, LLMError, OllamaClient
from codomax_shared.tools import current_datetime, safe_calculate, search_text


class FakeToolClient:
    def __init__(self, tool_calls):
        self.tool_calls = tool_calls
        self.requests = []

    def chat(self, messages, *, tools=None, **kwargs):
        self.requests.append(list(messages))
        assert tools == TOOL_SCHEMAS
        if self.tool_calls:
            calls, self.tool_calls = self.tool_calls, []
            raw_message = {"role": "assistant", "content": "", "tool_calls": calls}
            return {"content": "", "tool_calls": calls, "raw_message": raw_message, "model": "fake"}
        assert any(message.get("role") == "tool" for message in messages)
        return {
            "content": "The calculation is 391.",
            "tool_calls": [],
            "raw_message": {"role": "assistant", "content": "The calculation is 391."},
            "model": "fake",
        }


def _call(name, arguments, call_id="test-call"):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def test_three_tools_work_with_validated_inputs():
    assert safe_calculate("(17 * 23) + 1") == 392
    assert "T" in current_datetime()
    assert search_text("refund business", "Refunds arrive in five days.\nOffice hours are weekdays.") == [
        "Refunds arrive in five days."
    ]


def test_calculator_rejects_code_and_extreme_expressions():
    with pytest.raises(ValueError):
        safe_calculate("__import__('os').system('whoami')")
    with pytest.raises(ValueError):
        safe_calculate("2 ** 100")


def test_llm_selected_multiple_tools_execute_then_return_results_to_model():
    client = FakeToolClient(
        [
            _call("calculator", {"expression": "17 * 23"}),
            _call("current_datetime", {}),
        ]
    )
    result = Agent(client).run("Calculate 17 times 23 and tell me today's date.")
    assert [entry["tool"] for entry in result["tool_results"]] == ["calculator", "current_datetime"]
    assert result["tool_results"][0]["result"] == 391
    assert "T" in result["tool_results"][1]["result"]
    assert result["answer"] == "The calculation is 391."
    assert client.requests[0][-1]["content"].startswith("User task:")
    assert [message["role"] for message in client.requests[1][-2:]] == ["tool", "tool"]


def test_search_tool_can_only_search_caller_supplied_context():
    result = dispatch_tool_call(
        _call("search_text", {"query": "refund"}),
        memory_text="Refunds take 5 business days.",
    )
    assert result["result"] == ["Refunds take 5 business days."]
    missing = dispatch_tool_call(_call("search_text", {"query": "refund"}))
    assert "No user-provided" in missing["error"]


def test_tool_calls_reject_unknown_names_and_extra_arguments():
    unknown = dispatch_tool_call(_call("shell", {"command": "whoami"}))
    assert unknown["error"] == "Tool is not allowlisted."
    invalid = dispatch_tool_call(_call("calculator", {"expression": "2 + 2", "shell": "whoami"}))
    assert "exactly" in invalid["error"]
    unsafe = dispatch_tool_call(_call("calculator", {"expression": "__import__('os').system('whoami')"}))
    assert "Only numeric arithmetic" in unsafe["error"]


def test_agent_enforces_tool_call_limit_and_reports_model_failures():
    client = FakeToolClient([_call("calculator", {"expression": "1 + 1"})] * 4)
    with pytest.raises(LLMError, match="exceeded its limit"):
        Agent(client, max_tool_calls=3).run("Calculate four values.")

    class BrokenClient:
        def chat(self, *args, **kwargs):
            raise LLMError("local model unavailable")

    with pytest.raises(LLMError, match="unavailable"):
        Agent(BrokenClient()).run("Please help.")


def test_real_ollama_model_selects_and_completes_calculator_tool():
    client = OllamaClient(model="qwen3:8b", timeout=120)
    if "qwen3:8b" not in client.available_models():
        pytest.skip("qwen3:8b is not installed in the current Ollama instance.")
    result = Agent(client).run("Use the calculator tool to compute 17 * 23. Give the exact result.")
    assert result["tool_results"]
    assert result["tool_results"][0] == {"tool": "calculator", "result": 391}
    assert "391" in result["answer"]


def test_groq_agent_formats_tool_result_messages_with_call_id():
    class GroqToolClient:
        provider = "groq"

        def __init__(self):
            self.requests = []

        def chat(self, messages, *, tools=None, **kwargs):
            self.requests.append(list(messages))
            if len(self.requests) == 1:
                call = _call("calculator", {"expression": "17 * 23"}, "groq-call-123")
                return {
                    "content": "",
                    "tool_calls": [call],
                    "raw_message": {"role": "assistant", "content": "", "tool_calls": [call]},
                    "model": "openai/gpt-oss-20b",
                }
            tool_message = next(message for message in messages if message["role"] == "tool")
            assert tool_message["tool_call_id"] == "groq-call-123"
            assert tool_message["name"] == "calculator"
            assert '"result": 391' in tool_message["content"]
            return {
                "content": "The result is 391.",
                "tool_calls": [],
                "raw_message": {"role": "assistant", "content": "The result is 391."},
                "model": "openai/gpt-oss-20b",
            }

    result = Agent(GroqToolClient()).run("Calculate 17 times 23.")
    assert result["answer"] == "The result is 391."


def test_groq_tool_calls_work_across_rounds_when_content_is_null(monkeypatch):
    import json

    responses = [
        {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [_call("calculator", {"expression": "17 * 23"}, "round-one")],
                },
                "finish_reason": "tool_calls",
            }]
        },
        {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [_call("current_datetime", {}, "round-two")],
                },
                "finish_reason": "tool_calls",
            }]
        },
        {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "The calculation is 391.",
                    "tool_calls": [],
                },
                "finish_reason": "stop",
            }]
        },
    ]
    requests = []

    class FakeResponse:
        def __init__(self, value):
            self.value = value

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(self.value).encode()

    def fake_urlopen(request, timeout):
        requests.append(json.loads(request.data))
        return FakeResponse(responses.pop(0))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    result = Agent(GroqClient("test-key")).run("Calculate 17 * 23 and get the time.")

    assert result["answer"] == "The calculation is 391."
    assert len(requests) == 3
    tool_messages = [
        message
        for message in requests[-1]["messages"]
        if message["role"] == "tool"
    ]
    assert [message["tool_call_id"] for message in tool_messages] == [
        "round-one",
        "round-two",
    ]
    assert [message["name"] for message in tool_messages] == [
        "calculator",
        "current_datetime",
    ]
