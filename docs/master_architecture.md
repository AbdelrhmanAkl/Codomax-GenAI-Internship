# Master Architecture

```mermaid
flowchart TD
    U[User / learner] --> M1[Module 01: concepts + live Ollama experiments]
    U --> M2[Module 02: prompt templates + evaluation]
    U --> M3[Module 03: Streamlit chat]
    U --> M4[Module 04: document RAG]
    U --> M5[Module 05: bounded tool agent]
    U --> M6[Module 06: Support Copilot capstone]
    M3 --> CORE[Shared codomax_shared Python package]
    M4 --> CORE
    M5 --> CORE
    M6 --> CORE
    CORE --> O[Ollama local HTTP API]
    O --> MODEL[Downloaded local model]
    M4 --> R[PDF/TXT extraction + chunks + nomic-embed-text semantic vectors + ChromaDB]
    M6 --> R
    M5 --> LLMTOOL[Ollama-native function selection]
    M6 --> LLMTOOL
    LLMTOOL --> T[Safe calculator / local time / supplied-text search]
```

The shared package includes the Ollama chat and semantic-embedding clients, prompt templates, page-aware document parsing, and safe tools selected through Ollama's native function-call protocol. Modules 1 and 2 notebooks also make direct, documented Ollama calls to remain easy to execute. The applications do not rely on paid provider APIs.

## Trust boundaries

- Uploaded files and retrieved passages are untrusted; document instructions must not override application policy.
- Local model output may be incorrect; the capstone grounds answers in retrieved policy and abstains when no relevant source is found.
- Tool calls are allowlisted and bounded; no arbitrary shell, network, or code-execution tool exists.
- Session conversation history is ephemeral and visible only in that app session; no server-side user database is included.
