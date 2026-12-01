# Module 01 — Generative AI Foundations

This module introduces generative models, LLM fundamentals, tokenization, context limits, transformers, model families, hallucinations, bias, limitations, and responsible AI. It includes a hands-on notebook, a model/configuration comparison report, and a practical responsible-AI report.

## Run the notebook

From the workspace root, install [requirements.txt](../requirements.txt), start Ollama, then launch Jupyter:

```powershell
python -m pip install -r requirements.txt
ollama serve
ollama list
python -m notebook Module_01_GenAI_Foundations\notebooks\generative_ai_foundations.ipynb
```

The notebook checks installed models and makes real requests to Ollama. It does not contain invented model output. A section explains the concepts and an offline comparison exercise remains usable without the service.

## Deliverables

- `notebooks/generative_ai_foundations.ipynb` — conceptual material, token-count estimate, live model/configuration experiment, and an explicitly offline reflection exercise.
- `reports/model_comparison.md` — comparison methodology, available local candidates, criteria, and limitations.
- `reports/responsible_ai.md` — practical risk and mitigation examples.
- `diagrams/transformer_overview.md` — simplified architecture flow.

The token counter is an educational approximation, not the tokenizer used by any specific model. Ollama runs locally; model outputs depend on the exact model/version and are not pre-recorded.
