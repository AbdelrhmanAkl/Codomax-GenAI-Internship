"""Streamlit interface for retrieval-augmented document question answering."""

from __future__ import annotations

import os

import streamlit as st

from rag import answer_question, build_index
from codomax_shared.embeddings import EmbeddingError, FastEmbedEmbeddingClient, OllamaEmbeddingClient
from codomax_shared.llm import GroqClient, LLMError, OllamaClient

st.set_page_config(page_title="Chat With Your Documents", page_icon="📚", layout="wide")
st.title("Chat With Your Documents")
st.caption("Upload PDF/TXT files, retrieve relevant passages, and ask an Ollama or Groq model.")


@st.cache_resource
def get_fastembed_client() -> FastEmbedEmbeddingClient:
    return FastEmbedEmbeddingClient()


def get_groq_key() -> str:
    try:
        return str(st.secrets.get("GROQ_API_KEY", os.getenv("GROQ_API_KEY", ""))).strip()
    except Exception:
        return os.getenv("GROQ_API_KEY", "").strip()

with st.sidebar:
    provider = st.selectbox("AI Provider", ["Groq Cloud", "Local Ollama"])
    groq_key = ""
    selected_model = ""
    if provider == "Groq Cloud":
        groq_key = get_groq_key()
        if not groq_key:
            st.error("GROQ_API_KEY is not configured.")
            st.info("Add GROQ_API_KEY in Streamlit Cloud Secrets or your local .env file.")
        selected_model = st.text_input("Groq model", value="openai/gpt-oss-20b")
    else:
        ollama_llm = OllamaClient()
        try:
            available_models = ollama_llm.available_models()
        except LLMError as error:
            available_models = []
            st.error(f"Ollama is unavailable: {error}")
        selected_model = st.selectbox("Local model", available_models) if available_models else ""
        if not available_models:
            st.info("Start Ollama and install qwen3:8b or qwen2.5-coder:3b.")

    chunk_size = st.slider("Chunk size (words)", min_value=60, max_value=500, value=180, step=20)
    overlap = st.slider("Chunk overlap (words)", min_value=0, max_value=100, value=30, step=5)
    top_k = st.slider("Retrieved chunks", min_value=1, max_value=8, value=4)
    uploads = st.file_uploader("Upload PDF or TXT documents", type=["pdf", "txt"], accept_multiple_files=True)
    if st.button("Build / refresh index", disabled=not uploads):
        try:
            file_bytes = [(file.name, file.getvalue()) for file in uploads]
            if provider == "Groq Cloud":
                embedding_client = get_fastembed_client()
                llm_label = f"Groq {selected_model}"
            else:
                embedding_client = OllamaEmbeddingClient()
                llm_label = f"Ollama {selected_model}"
            st.session_state.rag_index = build_index(
                file_bytes,
                chunk_size=chunk_size,
                overlap=overlap,
                embedding_client=embedding_client,
            )
            st.session_state.rag_index_provider = provider
            st.session_state.rag_index_model = getattr(embedding_client, "model", llm_label)
            st.success(f"Indexed {len(st.session_state.rag_index.chunks)} chunks.")
        except (ValueError, RuntimeError, EmbeddingError) as error:
            st.error(f"Could not index documents: {error}")

index = st.session_state.get("rag_index")
if index is None:
    st.info("Upload documents and select **Build / refresh index**. A small sample policy is in `Module_04_RAG_System/data/`.")
else:
    if st.session_state.get("rag_index_provider") != provider:
        st.warning("The AI provider changed. Rebuild the index so queries use the matching embedding model.")
        st.stop()
    st.caption(f"Vector backend: {index.backend} · {len(index.chunks)} chunks")
    if not index.backend.startswith("ChromaDB cosine +"):
        st.warning(f"ChromaDB is unavailable; using semantic cosine search in memory ({index.backend}).")
    question = st.chat_input("Ask a question answered by your documents")
    if question:
        st.chat_message("user").markdown(question)
        with st.chat_message("assistant"):
            try:
                if provider == "Groq Cloud":
                    if not groq_key:
                        st.error("GROQ_API_KEY is not configured.")
                        st.stop()
                    llm_client = GroqClient(groq_key)
                else:
                    if not selected_model:
                        st.error("No local Ollama model is available.")
                        st.stop()
                    llm_client = OllamaClient(model=selected_model)
                result = answer_question(
                    question,
                    index,
                    client=llm_client,
                    top_k=top_k,
                    model=selected_model or None,
                )
                st.markdown(result["answer"])
                if result["model"]:
                    st.caption(f"Model: {result['model']} · index: {result['backend']}")
                with st.expander("Retrieved sources and similarity scores"):
                    for chunk, score in result["sources"]:
                        location = f"{chunk.source}, page {chunk.page}" if chunk.page else chunk.source
                        st.write(f"**{location}** · cosine similarity {score:.3f}")
                        st.write(chunk.text)
            except (LLMError, ValueError, EmbeddingError) as error:
                st.error(f"Could not answer the question: {error}")
