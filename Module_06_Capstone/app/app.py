"""Polished Streamlit customer-support copilot capstone."""

from __future__ import annotations

import streamlit as st

from assistant import CustomerSupportAssistant
from codomax_shared.llm import LLMError, OllamaClient
from rag import build_index

st.set_page_config(page_title="Support Copilot", page_icon="🛟", layout="wide")
st.title("Support Copilot")
st.caption("A local-first customer-support assistant grounded in policy documents, with source references and safe tools.")

with st.sidebar:
    st.header("Knowledge base")
    uploads = st.file_uploader("Add policy documents (PDF/TXT)", type=["pdf", "txt"], accept_multiple_files=True)
    if st.button("Build knowledge base", disabled=not uploads):
        try:
            st.session_state.capstone_index = build_index(
                [(file.name, file.getvalue()) for file in uploads]
            )
            st.success(f"Indexed {len(st.session_state.capstone_index.chunks)} passages.")
        except (ValueError, RuntimeError) as error:
            st.error(f"Could not build knowledge base: {error}")
    client = OllamaClient()
    try:
        models = client.available_models()
        selected_model = st.selectbox("Local model", models) if models else None
        if not models:
            st.warning("Ollama is running but has no installed model.")
    except LLMError as error:
        selected_model = None
        st.error(f"Ollama is unavailable: {error}")
    if st.button("Clear conversation"):
        st.session_state.capstone_history = []
        st.rerun()

if "capstone_history" not in st.session_state:
    st.session_state.capstone_history = []
if "capstone_index" not in st.session_state:
    st.session_state.capstone_index = CustomerSupportAssistant.default_policy()
    st.sidebar.caption("Using the included sample customer-support policy.")

index = st.session_state.capstone_index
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
    if not selected_model:
        st.warning("Start Ollama and install a local model to generate answers.")
    else:
        try:
            assistant = CustomerSupportAssistant(OllamaClient(model=selected_model))
            result = assistant.answer(
                question,
                index,
                history=st.session_state.capstone_history[:-1],
            )
            with st.chat_message("assistant"):
                st.markdown(result["answer"])
                if result["model"]:
                    st.caption(f"Model: {result['model']} · vector backend: {result['backend']} · API cost: $0.00")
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
        except (LLMError, ValueError) as error:
            st.error(f"Assistant request failed: {error}")
