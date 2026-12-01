"""Streamlit chat interface for a locally hosted Ollama model."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from codomax_shared.llm import LLMError, OllamaClient, estimate_tokens

st.set_page_config(page_title="Codomax Local AI Chat", page_icon="💬", layout="wide")
st.title("Local AI Chat")
st.caption("Private-by-default chat through Ollama on this computer. No paid API or key is used.")

client = OllamaClient()
try:
    available_models = client.available_models()
except LLMError as error:
    st.error(f"Ollama is unavailable: {error}")
    st.info("Start Ollama (`ollama serve`), check `ollama list`, then reload. Install a model with `ollama pull qwen3:8b` if needed.")
    st.stop()
if not available_models:
    st.warning("Ollama is running but has no downloaded models. Run `ollama pull qwen3:8b`, then reload.")
    st.stop()

with st.sidebar:
    st.header("Conversation settings")
    selected_model = st.selectbox("Local model", available_models)
    system_prompt = st.text_area(
        "System instructions",
        value="You are a helpful assistant. Be clear about uncertainty and do not invent facts.",
        height=120,
    )
    temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.1)
    max_tokens = st.slider("Maximum response tokens", min_value=64, max_value=1024, value=512, step=64)
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for item in st.session_state.messages:
    with st.chat_message(item["role"]):
        st.markdown(item["content"])

prompt = st.chat_input("Ask a question")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    request_messages = [{"role": "system", "content": system_prompt}]
    request_messages.extend(st.session_state.messages)
    with st.chat_message("assistant"):
        with st.spinner(f"Generating with {selected_model}…"):
            try:
                result = client.chat(
                    request_messages,
                    model=selected_model,
                    temperature=temperature,
                    num_predict=max_tokens,
                )
                response = result["content"]
                st.markdown(response)
                st.caption(
                    f"Model-reported tokens: {result['prompt_tokens']} input / "
                    f"{result['completion_tokens']} output · Local API cost: $0.00"
                )
                st.session_state.messages.append({"role": "assistant", "content": response})
            except (LLMError, ValueError) as error:
                st.error(f"Could not generate a response: {error}")

conversation_text = "\n".join(message["content"] for message in st.session_state.messages)
st.sidebar.caption(f"Conversation history: {len(st.session_state.messages)} messages")
st.sidebar.caption(f"Approx. history tokens: {estimate_tokens(conversation_text)} (estimate only)")
