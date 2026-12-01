"""Streamlit demonstration of a bounded, tool-using local agent."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codomax_shared.agent import Agent
from codomax_shared.llm import GroqClient, LLMError, OllamaClient

st.set_page_config(page_title="Codomax AI Agent", page_icon="🧭", layout="wide")
st.title("Bounded Tool-Using Agent")
st.write("Ask for arithmetic, the current local time, or a search in text you provide. Tool calls are allowlisted and displayed.")

with st.sidebar:
    st.header("Agent configuration")
    memory_text = st.text_area("Optional searchable notes", placeholder="Paste text the search tool may inspect.")
    provider = st.selectbox("AI Provider", ["Groq Cloud", "Local Ollama"])
    groq_key = ""
    model = ""
    model_client = None
    if provider == "Groq Cloud":
        try:
            groq_key = str(st.secrets.get("GROQ_API_KEY", os.getenv("GROQ_API_KEY", ""))).strip()
        except Exception:
            groq_key = os.getenv("GROQ_API_KEY", "").strip()
        if not groq_key:
            st.error("GROQ_API_KEY is not configured.")
        model = st.text_input("Groq model", value="openai/gpt-oss-20b")
        if groq_key:
            model_client = GroqClient(groq_key, model=model)
    else:
        ollama_client = OllamaClient()
        try:
            models = ollama_client.available_models()
        except LLMError as error:
            models = []
            st.error(f"Ollama is unavailable: {error}")
        model = st.selectbox("Local model", models) if models else None
        if not models:
            st.info("Start Ollama and install a model to generate the final response.")
        elif model:
            model_client = OllamaClient(model=model)

if "agent_history" not in st.session_state:
    st.session_state.agent_history = []

for turn in st.session_state.agent_history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])

task = st.chat_input("Example: Calculate 17 * 23 and tell me today's date")
if task and model_client:
    st.session_state.agent_history.append({"role": "user", "content": task})
    st.chat_message("user").markdown(task)
    try:
        result = Agent(model_client).run(
            task,
            memory=st.session_state.agent_history[:-1],
            memory_text=memory_text,
        )
        with st.chat_message("assistant"):
            st.markdown(result["answer"])
            with st.expander("Plan and tool results"):
                st.json(
                    {
                        "plan": result["plan"] or ["No tools needed; direct response."],
                        "tool_results": result["tool_results"],
                    }
                )
        st.session_state.agent_history.append({"role": "assistant", "content": result["answer"]})
    except (LLMError, ValueError) as error:
        st.error(f"Agent run failed: {error}")
elif task:
    if provider == "Groq Cloud":
        st.warning("Configure GROQ_API_KEY before asking the agent.")
    else:
        st.warning("No local model is available. Start Ollama and download a model before asking the agent.")
