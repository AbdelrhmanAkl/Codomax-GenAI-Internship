# Module 03 — Local LLM Chat Application

Streamlit chat application with provider selection for Ollama or Groq Cloud, role-tagged conversation history, editable system instructions, model selection, temperature/output controls, explicit error handling, and token counts. Ollama mode needs no API key; Groq mode requires `GROQ_API_KEY`.

## Run on Windows

From the workspace root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
ollama serve
ollama list
python -m streamlit run Module_03_LLM_Application\app\app.py
```

In Local Ollama mode, if no model is installed, run `ollama pull qwen3:8b`. Set `OLLAMA_HOST` and `OLLAMA_MODEL` in the environment (or load `.env` with your preferred environment manager) to configure the application. The app lists models reported by the running Ollama API; it does not pretend to have an offline text-generation fallback. Groq Cloud mode uses `GROQ_API_KEY` and the selected Groq model.

The provider selector initially chooses Groq Cloud; select **Local Ollama** in the sidebar to use your local model without a Groq key.

## Tests

```powershell
python -m pytest Module_03_LLM_Application\tests -q
```

The local history is held in Streamlit session state and is not persisted to a database. Approximate token display is explicitly labeled; exact counts come from Ollama when available.

## Architecture

```mermaid
flowchart LR
    U[User] --> S[Streamlit chat UI]
    S --> H[Session message history]
    S --> P{Provider}
    P -->|Local| C[OllamaClient]
    P -->|Cloud| G[GroqClient]
    C --> O[Ollama HTTP API]
    O --> M[Selected local model]
    M --> O --> C --> S
    G --> R[Groq API]
    R --> G --> S
```
