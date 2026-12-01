# Simplified decoder-only transformer

```mermaid
flowchart LR
    A[Prompt text] --> B[Tokenizer: token IDs]
    B --> C[Token embeddings + position information]
    C --> D[Repeated causal self-attention blocks]
    D --> E[Feed-forward layers]
    E --> F[Next-token scores]
    F --> G[Decoding / sampling]
    G --> H[Generated token]
    H --> I{Continue?}
    I -- yes: append token --> D
    I -- stop --> J[Output text]
```

Diagram is conceptual; real model implementations include additional details.
