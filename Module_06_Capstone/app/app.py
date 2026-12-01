"""Polished Streamlit customer-support copilot capstone."""

from __future__ import annotations

import os

import streamlit as st

from assistant import CustomerSupportAssistant
from codomax_shared.embeddings import EmbeddingError, FastEmbedEmbeddingClient, OllamaEmbeddingClient
from codomax_shared.llm import GroqClient, LLMError, OllamaClient
from rag import build_index

st.set_page_config(page_title="Support Copilot", page_icon="🛟", layout="wide")
st.title("Support Copilot")
st.caption("A local-first customer-support assistant grounded in policy documents, with source references and safe tools.")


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
    llm_client = None
    if provider == "Groq Cloud":
        groq_key = get_groq_key()
        if not groq_key:
            st.error("GROQ_API_KEY is not configured.")
            st.info("Add GROQ_API_KEY in Streamlit Cloud Secrets or your local .env file.")
        selected_model = st.text_input("Groq model", value="openai/gpt-oss-20b")
        if groq_key:
            llm_client = GroqClient(groq_key, model=selected_model)
    else:
        ollama_client = OllamaClient()
        try:
            models = ollama_client.available_models()
        except LLMError as error:
            models = []
            st.error(f"Ollama is unavailable: {error}")
        selected_model = st.selectbox("Local model", models) if models else ""
        if not models:
            st.warning("Ollama is running but has no installed model.")
        elif selected_model:
            llm_client = OllamaClient(model=selected_model)
    st.header("Knowledge base")
    uploads = st.file_uploader("Add policy documents (PDF/TXT)", type=["pdf", "txt"], accept_multiple_files=True)
    if st.button("Build knowledge base", disabled=not uploads):
        try:
            uploaded_policy_files = [
                (file.name, file.getvalue())
                for file in uploads
            ]
            if provider == "Groq Cloud":
                embedding_client = get_fastembed_client()
            else:
                if not selected_model:
                    st.error("No local Ollama model is available.")
                    st.stop()
                embedding_client = OllamaEmbeddingClient()
            st.session_state.capstone_index = build_index(
                uploaded_policy_files,
                embedding_client=embedding_client,
            )
            st.session_state.capstone_uploads = uploaded_policy_files
            st.session_state.capstone_provider = provider
            st.success(f"Indexed {len(st.session_state.capstone_index.chunks)} passages.")
        except (ValueError, RuntimeError, EmbeddingError) as error:
            st.error(f"Could not build knowledge base: {error}")
    if st.button("Clear conversation"):
        st.session_state.capstone_history = []
        st.rerun()

if "capstone_history" not in st.session_state:
    st.session_state.capstone_history = []
if (
    "capstone_index" not in st.session_state
    or st.session_state.get("capstone_provider") != provider
):
    try:
        embedding_client = (
            get_fastembed_client()
            if provider == "Groq Cloud"
            else OllamaEmbeddingClient()
        )
        uploaded_policy_files = st.session_state.get("capstone_uploads")
        st.session_state.capstone_index = (
            build_index(
                uploaded_policy_files,
                embedding_client=embedding_client,
            )
            if uploaded_policy_files
            else CustomerSupportAssistant.default_policy(
                embedding_client=embedding_client
            )
        )
        st.session_state.capstone_provider = provider
        st.sidebar.caption("Using the included sample customer-support policy.")
    except (ValueError, RuntimeError, EmbeddingError) as error:
        st.session_state.pop("capstone_index", None)
        st.error(f"Could not initialize the sample policy embeddings: {error}")

index = st.session_state.get("capstone_index")
if index is None:
    st.stop()
st.caption(f"Knowledge base: {len(index.chunks)} passages · vector backend: {index.backend}")
if not index.backend.startswith("ChromaDB cosine +"):
    st.warning(f"ChromaDB is unavailable; using semantic cosine search in memory ({index.backend}).")

for turn in st.session_state.capstone_history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])

question = st.chat_input("Ask about the uploaded policy, or request a calculation")
if question:
    st.session_state.capstone_history.append({"role": "user", "content": question})
    st.chat_message("user").markdown(question)
    if provider == "Groq Cloud" and not groq_key:
        st.warning("Configure GROQ_API_KEY to generate cloud answers.")
    elif provider == "Local Ollama" and not llm_client:
        st.warning("Start Ollama and install a local model to generate answers.")
    else:
        try:
            assistant = CustomerSupportAssistant(llm_client)
            result = assistant.answer(
                question,
                index,
                history=st.session_state.capstone_history[:-1],
            )
            with st.chat_message("assistant"):
                st.markdown(result["answer"])
                if result["model"]:
                    if provider == "Groq Cloud":
                        st.caption(
                            f"Provider: Groq Cloud · Model: {result['model']} · "
                            f"vector backend: {result['backend']}"
                        )
                    else:
                        st.caption(
                            f"Provider: Local Ollama · Model: {result['model']} · "
                            f"vector backend: {result['backend']} · API cost: $0.00"
                        )
                with st.expander("Sources, agent plan, and tools"):
                    for chunk, score in result["sources"]:
                        location = f"{chunk.source}, page {chunk.page}" if chunk.page else chunk.source
                        st.write(f"**{location}** · similarity {score:.3f}")
                        st.write(chunk.text)
                    st.json(
                        {
                            "plan": result["plan"] or ["No tool calls for this question."],
                            "tool_results": result["tool_results"],
                        }
                    )
            st.session_state.capstone_history.append({"role": "assistant", "content": result["answer"]})
        except (LLMError, ValueError, EmbeddingError) as error:
            st.error(f"Assistant request failed: {error}")
