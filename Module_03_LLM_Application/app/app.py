
"""Streamlit chat with local Ollama or hosted Groq."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]

if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from codomax_shared.llm import (
    GroqClient,
    LLMError,
    OllamaClient,
    estimate_tokens,
)


st.set_page_config(
    page_title="Codomax AI Chat",
    page_icon="💬",
    layout="wide",
)

st.title("LLM Application – AI Chat")

st.caption(
    "Chat with a real language model using local Ollama or hosted Groq."
)


with st.sidebar:
    st.header("Connection Settings")

    provider = st.selectbox(
        "AI Provider",
        ["Groq Cloud", "Local Ollama"],
    )

    if provider == "Groq Cloud":
        try:
            api_key = st.secrets.get(
                "GROQ_API_KEY",
                os.getenv("GROQ_API_KEY", ""),
            )
        except Exception:
            api_key = os.getenv("GROQ_API_KEY", "")

        selected_model = st.text_input(
            "Model",
            value="openai/gpt-oss-20b",
        )

        if not api_key:
            st.error("GROQ_API_KEY is not configured.")
            st.info(
                "Add GROQ_API_KEY in Streamlit Cloud Secrets "
                "or your local .env file."
            )
            st.stop()

        client = GroqClient(api_key)

    else:
        client = OllamaClient()

        try:
            available_models = client.available_models()

        except LLMError as error:
            st.error(f"Ollama is unavailable: {error}")
            st.info(
                "Start Ollama locally using `ollama serve`, "
                "then reload the application."
            )
            st.stop()

        if not available_models:
            st.warning(
                "Ollama is running but no downloaded models were found."
            )
            st.info("Run `ollama pull qwen3:8b` and reload.")
            st.stop()

        selected_model = st.selectbox(
            "Local model",
            available_models,
        )

    st.divider()

    st.header("Conversation Settings")

    system_prompt = st.text_area(
        "System Instructions",
        value=(
            "You are a helpful assistant. "
            "Be clear about uncertainty and do not invent facts."
        ),
        height=120,
    )

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.2,
        step=0.1,
    )

    max_tokens = st.slider(
        "Maximum Response Tokens",
        min_value=64,
        max_value=1024,
        value=512,
        step=64,
    )

    if st.button("Clear Conversation"):
        st.session_state.messages = []
        st.rerun()


if "messages" not in st.session_state:
    st.session_state.messages = []


for item in st.session_state.messages:
    with st.chat_message(item["role"]):
        st.markdown(item["content"])


prompt = st.chat_input("Ask a question")


if prompt:
    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt,
        }
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    request_messages = [
        {
            "role": "system",
            "content": system_prompt,
        }
    ]

    request_messages.extend(st.session_state.messages)

    with st.chat_message("assistant"):
        with st.spinner(f"Generating with {selected_model}..."):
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
                    f"Provider: {provider} | "
                    f"Model: {result['model']} | "
                    f"Tokens: {result['prompt_tokens']} input / "
                    f"{result['completion_tokens']} output"
                )

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response,
                    }
                )

            except (LLMError, ValueError) as error:
                st.error(
                    f"Could not generate a response: {error}"
                )


conversation_text = "\n".join(
    message["content"]
    for message in st.session_state.messages
)

st.sidebar.divider()

st.sidebar.caption(
    f"Conversation history: "
    f"{len(st.session_state.messages)} messages"
)

st.sidebar.caption(
    f"Approx. history tokens: "
    f"{estimate_tokens(conversation_text)} (estimate only)"
)
