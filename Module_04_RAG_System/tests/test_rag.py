from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Module_04_RAG_System" / "app"))

from codomax_shared.embeddings import (
    EmbeddingError,
    FastEmbedEmbeddingClient,
    OllamaEmbeddingClient,
)
from codomax_shared.llm import LLMError
from codomax_shared.retrieval import DocumentChunk, chunk_documents, extract_file, retrieve
from rag import ABSTENTION, MIN_RELEVANCE, VectorIndex, answer_question, build_index


class FakeEmbedding:
    model = "test-semantic"
    dimensions = 2

    def embed(self, texts):
        return [
            [1.0, 0.0] if ("refund" in text.lower() or "money back" in text.lower()) else [0.0, 1.0]
            for text in texts
        ]


class FakeLLM:
    def chat(self, messages, **kwargs):
        return {"content": "Refunds take 5 to 10 business days.", "model": "fake-model"}


def test_txt_extraction_and_page_aware_chunking():
    docs = extract_file("policy.txt", b"alpha beta gamma delta")
    chunks = chunk_documents(docs, chunk_size=2, overlap=1)
    assert [chunk.text for chunk in chunks] == ["alpha beta", "beta gamma", "gamma delta"]
    assert all(chunk.source == "policy.txt" for chunk in chunks)


def test_invalid_chunk_configuration_is_rejected():
    with pytest.raises(ValueError):
        chunk_documents([DocumentChunk("text", "file.txt")], chunk_size=5, overlap=5)


def test_semantic_retrieval_uses_vector_similarity_not_keyword_overlap():
    chunks = [
        DocumentChunk("Eligible refunds are issued to the original payment method.", "refunds.txt"),
        DocumentChunk("Our office is open on weekdays.", "hours.txt"),
    ]
    results = retrieve(
        "money back",
        chunks,
        embedding_client=FakeEmbedding(),
    )
    assert results[0][0].source == "refunds.txt"
    assert results[0][1] == pytest.approx(1.0)
    assert retrieve("   ", chunks, embedding_client=FakeEmbedding()) == []


def test_unsupported_question_abstains_without_calling_model():
    index = build_index(
        [("policy.txt", b"Refunds arrive within five business days.")],
        embedding_client=FakeEmbedding(),
    )
    result = answer_question("What is the capital of Mars?", index, client=FakeLLM())
    assert result["answer"] == ABSTENTION
    assert result["model"] is None


def test_relevant_question_uses_llm_and_returns_sources():
    index = build_index(
        [("policy.txt", b"Refunds arrive within five business days.")],
        embedding_client=FakeEmbedding(),
    )
    result = answer_question("When can I get my money back?", index, client=FakeLLM())
    assert result["answer"] == "Refunds take 5 to 10 business days."
    assert result["sources"][0][0].source == "policy.txt"
    assert result["backend"].endswith("(2-d)")


def test_model_errors_are_reported_to_caller():
    class BrokenLLM:
        def chat(self, messages, **kwargs):
            raise LLMError("model stopped")

    index = build_index([("policy.txt", b"Refunds arrive in five business days.")], embedding_client=FakeEmbedding())
    with pytest.raises(LLMError, match="model stopped"):
        answer_question("When do refunds arrive?", index, client=BrokenLLM())


def test_embedding_failure_is_explicit_when_building_index():
    class BrokenEmbedding:
        model = "missing-model"

        def embed(self, texts):
            raise EmbeddingError("embedding model is not installed")

    with pytest.raises(EmbeddingError, match="not installed"):
        build_index([("policy.txt", b"Refunds take time.")], embedding_client=BrokenEmbedding())


def test_unsupported_upload_type_is_rejected():
    with pytest.raises(ValueError, match="Unsupported"):
        extract_file("notes.docx", b"text")


def test_pdf_extraction_preserves_page_number():
    import pymupdf

    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Refunds take five business days.")
    content = pdf.tobytes()
    pdf.close()
    pages = extract_file("policy.pdf", content)
    assert len(pages) == 1
    assert pages[0].page == 1
    assert "Refunds" in pages[0].text


def test_pretrained_nomic_embeddings_have_verified_dimension_and_semantic_ranking():
    client = OllamaEmbeddingClient()
    chunks = [
        DocumentChunk(
            "Eligible refunds are sent within five to ten business days after the returned product is received.",
            "returns-policy.txt",
        ),
        DocumentChunk("Our office support hours are Monday through Friday.", "hours.txt"),
    ]
    index = VectorIndex(chunks, embedding_client=client)
    results = index.search("How soon will my money be returned after I send a product back?")
    unsupported = index.search("What is the capital city of Mars?")
    assert client.model == "nomic-embed-text"
    assert client.dimensions == 768
    assert index.embedding_dimensions == 768
    assert results[0][0].source == "returns-policy.txt"
    assert results[0][1] > unsupported[0][1]
    assert results[0][1] >= MIN_RELEVANCE
    assert unsupported[0][1] < MIN_RELEVANCE


def test_embedding_dimensions_and_http_failures_are_explicit(monkeypatch):
    client = OllamaEmbeddingClient(base_url="http://127.0.0.1:1", timeout=1)
    with pytest.raises(EmbeddingError, match="Could not generate embeddings"):
        client.embed(["a text"])
    with pytest.raises(ValueError, match="non-empty"):
        client.embed([" "])


def test_embedding_vectors_reject_dimension_changes(monkeypatch):
    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"embeddings":[[0.1,0.2]]}'

    client = OllamaEmbeddingClient()
    client.dimensions = 768
    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: FakeResponse())
    with pytest.raises(EmbeddingError, match="dimensions changed"):
        client.embed(["text"])


def test_fastembed_client_uses_supported_registry_model(monkeypatch):
    class FakeFastEmbedModel:
        def __init__(self):
            self.calls = 0

        def embed(self, texts):
            self.calls += 1
            return [[0.1] * 384 for _text in texts]

    fake_model = FakeFastEmbedModel()
    monkeypatch.setattr(
        "codomax_shared.embeddings._load_fastembed_model",
        lambda model_name, cache_dir=None: (fake_model, 384),
    )
    client = FastEmbedEmbeddingClient()
    vectors = client.embed(["مرحبا", "hello"])

    assert client.model == "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    assert client.dimensions == 384
    assert len(vectors) == 2
    assert len(vectors[0]) == 384


def test_fastembed_empty_input_and_dimension_mismatch(monkeypatch):
    monkeypatch.setattr(
        "codomax_shared.embeddings._load_fastembed_model",
        lambda model_name, cache_dir=None: (
            type("BrokenModel", (), {"embed": lambda self, texts: [[0.1] * 2]})(),
            384,
        ),
    )
    client = FastEmbedEmbeddingClient()
    assert client.embed([]) == []
    with pytest.raises(ValueError, match="non-empty"):
        client.embed([" "])
    with pytest.raises(EmbeddingError, match="dimensions changed"):
        client.embed(["text"])


def test_cloud_rag_uses_groq_client_and_fastembed_without_ollama(monkeypatch):
    class CloudEmbedding(FakeEmbedding):
        model = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        dimensions = 384

        def embed(self, texts):
            return [
                ([1.0] + [0.0] * 383)
                if ("refund" in text.lower() or "money back" in text.lower())
                else ([0.0] * 384)
                for text in texts
            ]

    class CloudGroq:
        provider = "groq"

        def chat(self, messages, *, model=None, **kwargs):
            assert model == "openai/gpt-oss-20b"
            return {
                "content": "Refund timing is 5 to 10 business days.",
                "tool_calls": [],
                "raw_message": {"role": "assistant", "content": "Refund timing is 5 to 10 business days."},
                "model": model,
            }

    index = build_index(
        [("policy.txt", b"Refunds arrive within five business days.")],
        embedding_client=CloudEmbedding(),
    )
    result = answer_question(
        "When can I get my money back?",
        index,
        client=CloudGroq(),
        model="openai/gpt-oss-20b",
    )
    assert result["model"] == "openai/gpt-oss-20b"
    assert "5 to 10" in result["answer"]
