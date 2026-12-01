from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from Module_06_Capstone.app.assistant import CustomerSupportAssistant
from codomax_shared.llm import LLMError


class FakeEmbedding:
    model = "test-semantic"
    dimensions = 2

    def embed(self, texts):
        return [
            [0.0, 1.0] if "capital" in text.lower() else [1.0, 0.0]
            for text in texts
        ]


class FakeAgentClient:
    def __init__(self):
        self.tool_done = False

    def chat(self, messages, *, tools=None, **kwargs):
        if not self.tool_done:
            question = messages[-1]["content"].lower()
            if "calculate" in question:
                self.tool_done = True
                call = {
                    "id": "capstone-call",
                    "type": "function",
                    "function": {"name": "calculator", "arguments": {"expression": "5 + 10"}},
                }
                return {
                    "content": "",
                    "tool_calls": [call],
                    "raw_message": {"role": "assistant", "content": "", "tool_calls": [call]},
                    "model": "fake-local",
                }
        return {
            "content": "Refund timing is 5 to 10 business days, according to the policy.",
            "tool_calls": [],
            "raw_message": {"role": "assistant", "content": "Refund timing is 5 to 10 business days."},
            "model": "fake-local",
        }


def test_capstone_uses_semantic_retrieval_and_llm_selected_tool_execution():
    assistant = CustomerSupportAssistant(FakeAgentClient())
    index = assistant.default_policy(embedding_client=FakeEmbedding())
    result = assistant.answer("Calculate 5 + 10 and tell me how long refunds take.", index)
    assert result["model"] == "fake-local"
    assert result["backend"].endswith("(2-d)")
    assert {"tool": "calculator", "result": 15} in result["tool_results"]
    assert result["plan"][0]["tool"] == "calculator"
    assert result["sources"][0][0].source == "customer_support_policy.txt"


def test_capstone_abstains_when_semantic_evidence_is_unsupported():
    client = FakeAgentClient()
    assistant = CustomerSupportAssistant(client)
    result = assistant.answer("What is the capital of Mars?", assistant.default_policy(FakeEmbedding()))
    assert result["model"] is None
    assert "couldn't find" in result["answer"]
    assert not client.tool_done


def test_capstone_rejects_empty_question():
    assistant = CustomerSupportAssistant(FakeAgentClient())
    with pytest.raises(ValueError, match="1–2,000"):
        assistant.answer(" ", assistant.default_policy(FakeEmbedding()))


def test_capstone_reports_local_model_errors():
    class BrokenClient:
        def chat(self, *args, **kwargs):
            raise LLMError("test model outage")

    assistant = CustomerSupportAssistant(BrokenClient())
    with pytest.raises(LLMError, match="test model outage"):
        assistant.answer(
            "When do refunds arrive?",
            assistant.default_policy(FakeEmbedding()),
        )


def test_real_capstone_uses_semantic_retrieval_and_llm_selected_calculator():
    from codomax_shared.embeddings import EmbeddingError, OllamaEmbeddingClient
    from codomax_shared.llm import OllamaClient

    llm = OllamaClient(model="qwen3:8b", timeout=180)
    if "qwen3:8b" not in llm.available_models():
        pytest.skip("qwen3:8b is not installed in the current Ollama instance.")
    embedding = OllamaEmbeddingClient()
    try:
        embedding.embed(["Check whether the local semantic embedding model is available."])
    except EmbeddingError as error:
        pytest.skip(f"Local semantic embedding model is unavailable: {error}")
    assistant = CustomerSupportAssistant(llm)
    result = assistant.answer(
        "Use the calculator tool to compute 5 + 10, and tell me the refund processing time from the policy.",
        assistant.default_policy(embedding),
    )
    assert result["backend"].endswith("(768-d)")
    assert result["sources"][0][0].source == "customer_support_policy.txt"
    assert {"tool": "calculator", "result": 15} in result["tool_results"]
    assert "5 to 10 business days" in result["answer"]


def test_cloud_capstone_sample_policy_uses_fastembed_and_groq_format():
    class GroqCapstoneClient:
        provider = "groq"

        def __init__(self):
            self.called_tools = False

        def chat(self, messages, *, tools=None, **kwargs):
            if not self.called_tools:
                self.called_tools = True
                call = {
                    "id": "capstone-groq-call",
                    "type": "function",
                    "function": {"name": "calculator", "arguments": {"expression": "5 + 10"}},
                }
                return {
                    "content": "",
                    "tool_calls": [call],
                    "raw_message": {"role": "assistant", "content": "", "tool_calls": [call]},
                    "model": "openai/gpt-oss-20b",
                }
            tool_message = next(message for message in messages if message["role"] == "tool")
            assert tool_message["tool_call_id"] == "capstone-groq-call"
            assert tool_message["name"] == "calculator"
            return {
                "content": "The result is 15 and the policy lists 5 to 10 business days.",
                "tool_calls": [],
                "raw_message": {"role": "assistant", "content": "The result is 15."},
                "model": "openai/gpt-oss-20b",
            }

    class CloudEmbedding(FakeEmbedding):
        model = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        dimensions = 384

        def embed(self, texts):
            return [
                [1.0] + [0.0] * 383
                if "refund" in text.lower() or "processing" in text.lower()
                else [0.0] * 384
                for text in texts
            ]

    assistant = CustomerSupportAssistant(GroqCapstoneClient())
    index = assistant.default_policy(embedding_client=CloudEmbedding())
    result = assistant.answer(
        "Calculate 5 + 10 and tell me the refund processing time.",
        index,
    )

    assert index.backend.endswith("(384-d)")
    assert result["model"] == "openai/gpt-oss-20b"
    assert {"tool": "calculator", "result": 15} in result["tool_results"]
