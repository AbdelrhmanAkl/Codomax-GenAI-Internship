# Module 06 — Capstone: Support Copilot

## Business use case

A customer-support copilot answers questions using an approved policy corpus, highlights source passages, abstains when retrieval is insufficient, and can execute narrow safe tools such as arithmetic or a local date lookup. Conversation context is held in the UI session. It is designed as a human-assist demo, not an autonomous decision-maker.

## Integrated components

- **LLM:** Ollama local chat model.
- **Prompt engineering:** explicit grounded answer and abstention instructions.
- **RAG:** PDF/TXT extraction, word chunking, pretrained local `nomic-embed-text` vectors (768 dimensions on the verified model), ChromaDB cosine retrieval.
- **Tool calling / agent:** local LLM selects native Ollama function calls; safe calculator, local time, and supplied-text search execute only after argument validation.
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

## Tests

```powershell
python -m pytest Module_06_Capstone\tests -q
```

Run all module tests with `python -m pytest -q`.

## Screenshots and demo video

The included screenshot below is genuine. Capture any additional screenshots requested and follow [`docs/demo_video.md`](docs/demo_video.md) to make a short authentic recording.

The current workspace includes [`docs/support_copilot_actual.png`](docs/support_copilot_actual.png), captured from the running Streamlit app after a real local-model response combining a refund-policy question with a calculator request. The screenshot shows the semantic similarity/source passage and executed calculator plus document-search tools.

## Free deployment options

The application depends on a local Ollama HTTP service and local model files; hosted Streamlit Community Cloud does not provide this local service by default. Free deployment is feasible on a machine you control (e.g. demo over a private network after considering access controls), or on a free compute host that explicitly supports running Ollama and storing model files. Verify current provider limits and policies before deploying; there is no guaranteed free hosted GPU or model endpoint. Do not expose unauthenticated Ollama or private customer documents publicly.

## Architecture

See [`docs/architecture.md`](docs/architecture.md) for the Mermaid architecture diagram.

## Limitations

Embeddings use the pretrained local `nomic-embed-text` model. Semantic similarity is not calibrated confidence. ChromaDB indexes are in-memory for a session, so restart requires re-indexing. Scanned PDFs require OCR. Tool selection is LLM-driven but bounded to three validated allowlisted tools. No real customer information should be uploaded without permission. Human review remains necessary.
