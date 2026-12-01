# Support Copilot Architecture

```mermaid
flowchart TD
    U[Customer / demo user] --> UI[Streamlit Support Copilot]
    UI --> MEM[Recent conversation memory]
    UI --> DOC[PDF/TXT policy upload or sample policy]
    DOC --> EXT[Text extraction + page metadata]
    EXT --> CH[Word chunking]
    CH --> EMB[Ollama nomic-embed-text semantic embeddings]
    EMB --> VDB[ChromaDB cosine search]
    U --> Q[Question]
    Q --> QUERY[Ollama nomic-embed-text query vector]
    QUERY --> VDB
    VDB --> G{Relevant policy evidence?}
    G -->|Yes: include passages| SELECT[Ollama native function/tool selection]
    G -->|No: tool-only task| SELECT
    SELECT --> TOOLS[Validated calculator / date-time / policy-text search]
    TOOLS --> PROMPT[Grounded support prompt + evidence + tool results]
    MEM --> PROMPT
    PROMPT --> LLM[Local Ollama model]
    LLM --> UI
    VDB --> SRC[Source filenames / pages / similarity]
    SRC --> UI
    G -->|No evidence and no successful tool| ABSTAIN[Explicit abstention]
    ABSTAIN --> UI
```

The local model is a generation service, not a source of policy truth. The retrieval threshold is a simple heuristic and must be calibrated for the chosen corpus/model.
