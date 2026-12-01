# Support Copilot Architecture

```mermaid
flowchart TD
    U[Customer / demo user] --> UI[Streamlit Support Copilot]
    UI --> MEM[Recent conversation memory]
    UI --> DOC[PDF/TXT policy upload or sample policy]
    DOC --> EXT[Text extraction + page metadata]
    EXT --> CH[Word chunking]
    CH --> EP{Embedding provider}
    EP -->|Local| EMB1[Ollama nomic-embed-text, 768-d]
    EP -->|Cloud| EMB2[FastEmbed multilingual ONNX, 384-d]
    EMB1 --> VDB[ChromaDB cosine search]
    EMB2 --> VDB
    U --> Q[Question]
    Q --> QUERY[Same embedding model as indexed documents]
    QUERY --> VDB
    VDB --> G{Relevant policy evidence?}
    G -->|Yes: include passages| SELECT[Provider-native function/tool selection]
    G -->|No: tool-only task| SELECT
    SELECT --> TOOLS[Validated calculator / date-time / policy-text search]
    TOOLS --> PROMPT[Grounded support prompt + evidence + tool results]
    MEM --> PROMPT
    PROMPT --> LLM{Selected chat provider}
    LLM -->|Local| OLLAMA[Local Ollama]
    LLM -->|Cloud| GROQ[Groq Cloud]
    OLLAMA --> UI
    GROQ --> UI
    VDB --> SRC[Source filenames / pages / similarity]
    SRC --> UI
    G -->|No evidence and no successful tool| ABSTAIN[Explicit abstention]
    ABSTAIN --> UI
```

The selected model is a generation service, not a source of policy truth. Retrieval vectors always use the embedding model selected when the index was built. The retrieval threshold is a simple heuristic and must be calibrated for the chosen corpus/model.
