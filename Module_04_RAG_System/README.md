# Module 04 — Chat With Your Documents (RAG)

Pipeline: PDF/TXT upload → text extraction with filename/page metadata → configurable word chunking → pretrained `nomic-embed-text` semantic embeddings through local Ollama (`/api/embed`, verified 768 dimensions) → ChromaDB cosine vector search → top-k context → local Ollama generation → source display and unsupported-question abstention.

## Run

From the workspace root:

```powershell
python -m pip install -r Module_04_RAG_System\requirements.txt
ollama serve
python -m streamlit run Module_04_RAG_System\app\app.py
```

Ensure the embedding model is installed (`ollama pull nomic-embed-text`), upload `data/customer_support_policy.txt`, build the index, and ask a policy question. The app displays an actionable error if Ollama or the embedding model is unavailable; there is no lexical embedding fallback. Use `data`/OCR limitations below as appropriate.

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
    C --> E[Ollama nomic-embed-text pretrained vectors]
    E --> V[ChromaDB cosine vector collection]
    Q[Question] --> QE[Same local embedding]
    QE --> V --> R[Top-k passages + page refs]
    R --> G{Relevant evidence?}
    G -- no --> A[Explicit abstention]
    G -- yes --> L[Ollama grounded prompt]
    L --> O[Answer + source panel]
```

## Limitations

Embeddings use the pretrained local `nomic-embed-text` model via Ollama; this machine returned 768 dimensions. ChromaDB stores cosine vectors; if ChromaDB is absent, the explicitly labeled in-memory cosine index still uses the same semantic embeddings. The 0.42 abstention threshold is a conservative heuristic, not calibrated confidence. Scanned PDFs require OCR. Indexes are held in Streamlit session memory and must be rebuilt after a restart. Never upload confidential documents unless your handling policy permits it.
