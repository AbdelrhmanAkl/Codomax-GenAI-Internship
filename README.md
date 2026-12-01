# Codomax Generative AI Internship Workspace

Six practical modules for Generative AI foundations, prompt engineering, local LLM applications, RAG, tool-using agents, and a customer-support capstone. Primary language: Python 3.11+. Local Ollama mode needs no API key; optional Groq Cloud mode uses a provider API key and may be subject to Groq pricing and limits.

## Environment verified during implementation

- Python 3.11.9 is the default `python`; Python 3.13 is also installed.
- Ollama 0.40.19 API responded and reported `qwen3:8b` and `qwen2.5-coder:3b`.
- `nomic-embed-text:latest` was downloaded and tested through `/api/embed`; the API returned vectors of 768 dimensions.
- Reported hardware: 23.7 GB RAM, Intel Core i7-14700HX, NVIDIA GeForce RTX 5060 Laptop GPU (4 GB adapter memory as reported by Windows).
- PyMuPDF, pytest, and httpx were present; Streamlit and ChromaDB were not present in the initial package inventory. Install project requirements before running the apps.
- These are environment observations, not a promise of performance on another computer.

## Quick start (Windows PowerShell)

From the workspace root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama serve
ollama list
```

In another terminal, launch the module you want:

```powershell
python -m streamlit run Module_03_LLM_Application\app\app.py
python -m streamlit run Module_04_RAG_System\app\app.py
python -m streamlit run Module_05_AI_Agents\app\app.py
python -m streamlit run Module_06_Capstone\app\app.py
```

The apps initially select **Groq Cloud**; choose **Local Ollama** in each sidebar for local use. In Local Ollama mode, the chat, agent, and capstone need an installed Ollama chat model. If needed, use `ollama pull qwen3:8b`. Modules 4 and 6 also require `ollama pull nomic-embed-text` for local semantic vectors. Groq Cloud mode uses Groq for chat and FastEmbed/ONNX for Module 4/6 embeddings; set `GROQ_API_KEY` in Streamlit Cloud Secrets or your local environment. The applications clearly report unavailable models/services; they do not substitute feature-hash or fake model output.

For PDF vector search, RAG, and capstone, install their optional ChromaDB dependency:

```powershell
python -m pip install -r Module_04_RAG_System\requirements.txt
```

Module 04 and the capstone use provider-matched semantic embeddings (Ollama `nomic-embed-text`, 768 dimensions, or FastEmbed multilingual, 384 dimensions) stored/retrieved with ChromaDB cosine similarity. Module 05 and the capstone use provider-native tool calls, validated and dispatched against an allowlist.

Create `.env` from `.env.example` if you want to configure `OLLAMA_HOST`, `OLLAMA_MODEL`, or `OLLAMA_EMBED_MODEL`. These applications use environment variables and require no secret key.

## Streamlit Cloud provider mode

Set `GROQ_API_KEY` in the Streamlit app secrets to enable Groq Cloud. Modules 04 and 06 use FastEmbed/ONNX on the Streamlit host for embeddings: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, verified at 384 dimensions. Modules 03 and 05 use Groq for generation. Cloud mode never calls `localhost:11434`; Ollama remains available as the provider selected for local Windows use.

## Modules

| Module | Deliverables | Run / learn more |
|---|---|---|
| 01 — Generative AI Foundations | Concepts notebook, live three-configuration Ollama comparison, model comparison and responsible AI reports | [Module 01 README](Module_01_GenAI_Foundations/README.md) |
| 02 — Prompt Engineering | Reusable email/CV/summary/coding/research templates and weak-vs-optimized notebook | [Module 02 README](Module_02_Prompt_Engineering/README.md) |
| 03 — LLM Application | Streamlit Ollama/Groq chat, history, system prompt, model settings, token display, tests | [Module 03 README](Module_03_LLM_Application/README.md) |
| 04 — RAG System | PDF/TXT ingestion, provider-matched vectors, ChromaDB, source citations, abstention, evaluation notebook | [Module 04 README](Module_04_RAG_System/README.md) |
| 05 — AI Agents | Streamlit Ollama/Groq app, three bounded tools, visible plan, multi-step execution, safety tests | [Module 05 README](Module_05_AI_Agents/README.md) |
| 06 — Capstone | Integrated support copilot using Ollama or Groq, prompts, RAG, vectors, tools, and session memory | [Module 06 README](Module_06_Capstone/README.md) |

## Tests

```powershell
python -m pytest -q
```

Tests include deterministic fixtures plus local Ollama integration checks for semantic ranking and genuine LLM tool selection. Run them with both `qwen3:8b` and `nomic-embed-text` installed. Results must be rerun on another target machine.

## Second-stage quality audit (2026-12-02)

- `nomic-embed-text:latest` was pulled locally and verified against Ollama `/api/embed`: **768 vector dimensions**. RAG and capstone now use these pretrained semantic vectors with ChromaDB cosine similarity; the in-memory fallback also uses the same semantic vectors.
- Qwen3's actual Ollama native tool-call round-trip was verified; Module 05 and the capstone validate and execute allowlisted tool calls and return results to the model.
- The four Streamlit apps were exercised through their main UI workflows: local chat response; TXT upload/index/semantic answer/unsupported-question abstention; agent calculator + date tools; and capstone semantic policy answer with calculator/search tools plus unsupported-question abstention.
- `python -m pytest -q`: **29 passed** (including live local Ollama embedding and tool-selection checks).
- The executed RAG notebook records retrieved/unsupported query scores; the `0.42` relevance threshold is a simple corpus-specific heuristic, not calibrated confidence.

## Architecture and submission

- [Master architecture](docs/master_architecture.md)
- [Submission checklist mapped to the requirements](docs/submission_checklist.md)
- [Capstone demo recording instructions](Module_06_Capstone/docs/demo_video.md)

Review the included genuine capstone screenshot and capture any additional module screens/video requested. Do not present mock output or unexecuted tests as real results.
An actual capstone screenshot from a live local run is included at [support_copilot_actual.png](Module_06_Capstone/docs/support_copilot_actual.png).

## GitHub publishing

From the workspace root, review `.gitignore`, ensure `.env` and all personal documents are excluded, then:

```powershell
git init
git add .
git status
git commit -m "Build Codomax generative AI internship workspace"
git branch -M main
git remote add origin https://github.com/<YOUR-USERNAME>/<YOUR-REPOSITORY>.git
git push -u origin main
```

Create the repository on GitHub first. Replace the placeholder remote URL yourself. Never commit secrets, private uploaded documents, or unapproved generated/user data.

## Limitations

Local model quality/speed depends on Ollama, model version, and machine resources. Semantic similarity and the heuristic relevance threshold are not calibrated confidence; retrieval needs evaluation against the intended corpus. ChromaDB indexes are in-memory and need rebuilding after restart. Scanned PDFs need OCR. Demo video recording and final portal submission remain manual.
