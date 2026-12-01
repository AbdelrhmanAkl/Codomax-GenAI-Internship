# Module 04 — Chat With Your Documents (RAG)

Pipeline: PDF/TXT upload → text extraction with filename/page metadata → configurable word chunking → provider-matched pretrained embeddings → ChromaDB cosine vector search → top-k context → Ollama or Groq generation → source display and unsupported-question abstention.

## Run

From the workspace root:

```powershell
python -m pip install -r Module_04_RAG_System\requirements.txt
ollama serve
python -m streamlit run Module_04_RAG_System\app\app.py
```

For local mode, ensure the embedding model is installed (`ollama pull nomic-embed-text`). Then upload `data/customer_support_policy.txt`, build the index, and ask a policy question. The app displays an actionable error if the selected provider or embedding model is unavailable; there is no lexical embedding fallback. Use `data`/OCR limitations below as appropriate.

In **Local Ollama** mode, Ollama supplies both `nomic-embed-text` vectors (768 dimensions) and chat generation. In **Groq Cloud** mode, the app uses Groq for chat and FastEmbed with `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dimensions) running locally on the Streamlit host CPU/ONNX runtime. Set `GROQ_API_KEY` for Groq mode. Rebuild the index after changing provider or embedding model.

The provider selector initially chooses Groq Cloud; select **Local Ollama** in the sidebar for local-only use.

## Tests and evaluation

```powershell
python -m pytest Module_04_RAG_System\tests -q
python -m notebook Module_04_RAG_System\notebooks\rag_evaluation.ipynb
```

## Architecture

```mermaid
flowchart LR
    F[PDF or TXT upload] --> X[PyMuPDF / UTF-8 extraction]
    X --> C[Overlapping word chunks + source metadata]
    C --> P{Provider}
    P -->|Local| E1[Ollama nomic-embed-text]
    P -->|Groq Cloud| E2[FastEmbed multilingual ONNX]
    E1 --> V[ChromaDB cosine vector collection]
    E2 --> V
    Q[Question] --> QE[Same index embedding model]
    QE --> V --> R[Top-k passages + page refs]
    R --> G{Relevant evidence?}
    G -- no --> A[Explicit abstention]
    G -- yes --> L[Selected provider grounded prompt]
    L --> O[Answer + source panel]
```

## Limitations

Local embeddings use `nomic-embed-text` via Ollama (768 dimensions); Groq Cloud mode uses FastEmbed's multilingual model (384 dimensions) on CPU. ChromaDB stores cosine vectors; if ChromaDB is absent, the explicitly labeled in-memory cosine index still uses the same semantic embeddings. The 0.42 abstention threshold is a conservative heuristic, not calibrated confidence. Scanned PDFs require OCR. Indexes are held in Streamlit session memory and must be rebuilt after a restart. Groq API pricing and rate limits are controlled by Groq; verify current terms. Never upload confidential documents unless your handling policy permits it.
