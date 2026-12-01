# Local Model Comparison — Measurement Plan

## Environment inventory

The project environment inspection on this machine found Ollama `0.40.19`, with `qwen3:8b` (reported size 5.2 GB) and `qwen2.5-coder:3b` (reported size 1.9 GB) installed. The Ollama HTTP API listed both. Hardware reported 23.7 GB RAM and an NVIDIA GeForce RTX 5060 Laptop GPU with 4 GB reported adapter memory. This is an environment snapshot, not a benchmark. It may change on another machine.

## Candidates and recorded local run

| Candidate | Intended comparison | Status |
|---|---|---|
| `qwen3:8b`, temperature 0.2 | General instruction following | 4.72 s wall time; 109 output tokens; returned three bullets and one limitation |
| `qwen2.5-coder:3b`, temperature 0.2 | Smaller code-oriented model on the same plain-language task | 7.13 s; hit 180-token output limit; repeated a bullet label and ended mid-sentence |
| `qwen3:8b`, temperature 0.8 | Sampling configuration comparison | 8.75 s; 109 output tokens; returned three bullets and one limitation |

One real run of each configuration was performed on 2026-12-01 with the same three-bullet context-window question and `num_predict=180`. Requests used Ollama's `think=false`; an earlier Qwen3 request with thinking enabled used its token budget without returning visible answer text. The application and notebook now disable that mode for supported models, and the client rejects an empty answer. The three response samples were fetched from the local Ollama API; the observations above summarize those outputs rather than claiming repeated benchmark results.

The smaller code-oriented model's response began plausibly but used the entire generation budget and stopped mid-sentence; it also suggested "overfitting" as a context-length limitation, which was not substantiated. The Qwen3 responses were complete in this run and included computational cost/latency as a limitation. This is a qualitative observation from one prompt, not a general model ranking.

## Evaluation protocol

1. Record model name/version, prompt, options, date, and cold/warm status.
2. Measure wall-clock latency and use reported token counts only as model-reported metadata.
3. Score instruction adherence (0–2), factual correctness against cited course material (0–2), uncertainty handling (0–2), and clarity (0–2). Keep evidence and scores separate.
4. Repeat the same configuration at least three times before making claims about variability.
5. Treat evaluation as prompt-specific; do not generalize a small sample to all tasks or users.

The notebook provides the live comparison and prints each actual response for inspection. The recorded timing above is wall-clock for a single request; model load/cache state was not controlled, so timings are not directly comparable. Re-run the notebook for additional samples and complete the scoring protocol above before drawing stronger conclusions.
