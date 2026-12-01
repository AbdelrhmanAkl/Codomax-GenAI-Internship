# Module 06 — Capstone: Support Copilot

## Business use case

A customer-support copilot answers questions using an approved policy corpus, highlights source passages, abstains when retrieval is insufficient, and can execute narrow safe tools such as arithmetic or a local date lookup. Conversation context is held in the UI session. It is designed as a human-assist demo, not an autonomous decision-maker.

## Integrated components

- **LLM:** Ollama locally or Groq Cloud.
- **Prompt engineering:** explicit grounded answer and abstention instructions.
- **RAG:** PDF/TXT extraction, word chunking, Ollama `nomic-embed-text` vectors locally (768 dimensions) or FastEmbed multilingual vectors in Cloud mode (384 dimensions), ChromaDB cosine retrieval.
- **Tool calling / agent:** provider-native Ollama or Groq function calls; safe calculator, local time, and supplied-text search execute only after argument validation.
- **Memory:** recent conversation messages in Streamlit session state.
- **Trust:** retrieved source filenames/pages, visible tool results, explicit unsupported-question path.

## Run locally (Windows)

From the workspace root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r Module_06_Capstone\requirements.txt
Copy-Item Module_06_Capstone\.env.example .env
ollama serve
ollama pull qwen3:8b
ollama pull nomic-embed-text
python -m streamlit run Module_06_Capstone\app\app.py
```

If the models are already installed, `ollama pull` is unnecessary. The app starts with the supplied sample policy; optionally upload the same organization's authorized PDF/TXT policy and build an index. The UI reports embedding model and vector dimensions.

The provider selector initially chooses Groq Cloud; select **Local Ollama** in the sidebar for local-only use.

## Tests

```powershell
python -m pytest Module_06_Capstone\tests -q
```

Run all module tests with `python -m pytest -q`.

## Screenshots and demo video

The included screenshot below is genuine. Capture any additional screenshots requested and follow [`docs/demo_video.md`](docs/demo_video.md) to make a short authentic recording.

The current workspace includes [`docs/support_copilot_actual.png`](docs/support_copilot_actual.png), captured from the running Streamlit app after a real local-model response combining a refund-policy question with a calculator request. The screenshot shows the semantic similarity/source passage and executed calculator plus document-search tools.

## Cloud deployment

Select **Groq Cloud** and set `GROQ_API_KEY` in Streamlit Community Cloud Secrets. Cloud mode uses Groq text generation and a FastEmbed/ONNX multilingual embedding model on the Streamlit host, so it does not connect to your local Ollama service. The embedding model is downloaded on first use and cached in the app process. Set `OLLAMA_HOST` and Ollama models only for local mode.

## Architecture

See [`docs/architecture.md`](docs/architecture.md) for the Mermaid architecture diagram.

## Limitations

Embeddings use pretrained `nomic-embed-text` locally or the multilingual FastEmbed/ONNX model in Groq Cloud mode. Semantic similarity is not calibrated confidence. ChromaDB indexes are in-memory for a session, so restart requires re-indexing. Scanned PDFs require OCR. Tool selection is LLM-driven but bounded to three validated allowlisted tools. Groq API pricing and rate limits are controlled by Groq; verify current terms. No real customer information should be uploaded without permission. Human review remains necessary.
