"""Streamlit interface for retrieval-augmented document question answering."""

from __future__ import annotations

import streamlit as st

from rag import answer_question, build_index
from codomax_shared.llm import LLMError, OllamaClient

st.set_page_config(page_title="Chat With Your Documents", page_icon="📚", layout="wide")
st.title("Chat With Your Documents")
st.caption("Upload PDF/TXT files, retrieve relevant passages, and ask a local Ollama model.")

with st.sidebar:
    chunk_size = st.slider("Chunk size (words)", min_value=60, max_value=500, value=180, step=20)
    overlap = st.slider("Chunk overlap (words)", min_value=0, max_value=100, value=30, step=5)
    top_k = st.slider("Retrieved chunks", min_value=1, max_value=8, value=4)
    uploads = st.file_uploader("Upload PDF or TXT documents", type=["pdf", "txt"], accept_multiple_files=True)
    if st.button("Build / refresh index", disabled=not uploads):
        try:
            file_bytes = [(file.name, file.getvalue()) for file in uploads]
            st.session_state.rag_index = build_index(file_bytes, chunk_size=chunk_size, overlap=overlap)
            st.success(f"Indexed {len(st.session_state.rag_index.chunks)} chunks.")
        except (ValueError, RuntimeError) as error:
            st.error(f"Could not index documents: {error}")

index = st.session_state.get("rag_index")
if index is None:
    st.info("Upload documents and select **Build / refresh index**. A small sample policy is in `Module_04_RAG_System/data/`.")
else:
    st.caption(f"Vector backend: {index.backend} · {len(index.chunks)} chunks")
    if not index.backend.startswith("ChromaDB cosine +"):
        st.warning(f"ChromaDB is unavailable; using semantic cosine search in memory ({index.backend}).")
    question = st.chat_input("Ask a question answered by your documents")
    if question:
        st.chat_message("user").markdown(question)
        with st.chat_message("assistant"):
            try:
                result = answer_question(question, index, top_k=top_k)
                st.markdown(result["answer"])
                if result["model"]:
                    st.caption(f"Model: {result['model']} · index: {result['backend']}")
                with st.expander("Retrieved sources and similarity scores"):
                    for chunk, score in result["sources"]:
                        location = f"{chunk.source}, page {chunk.page}" if chunk.page else chunk.source
                        st.write(f"**{location}** · cosine similarity {score:.3f}")
                        st.write(chunk.text)
            except (LLMError, ValueError) as error:
                st.error(f"Could not answer the question: {error}")
