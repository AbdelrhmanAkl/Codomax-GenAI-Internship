# Submission Checklist

Use the status column only after personally verifying each item. “Implemented” means an artifact exists; it does not mean you have run, recorded, or uploaded it.

| Codomax objective | Workspace deliverable | Status / manual verification |
|---|---|---|
| Module 01 concepts: GenAI, LLMs, tokens, context, transformers, model types | `Module_01_GenAI_Foundations/notebooks/generative_ai_foundations.ipynb` | Implemented; notebook executed and outputs saved |
| Module 01 model/config comparison (3 configurations) | Notebook + `reports/model_comparison.md` | Live; run three Ollama configurations and record actual results |
| Module 01 prompts/outputs comparison | Notebook live comparison | Execute with installed Ollama; preserve actual output |
| Module 01 responsible AI | `reports/responsible_ai.md` | Implemented |
| Module 02 prompting patterns and reusable templates | `Module_02_Prompt_Engineering/prompt_templates/templates.md` and notebook | Implemented; run optional live cell |
| Module 02 prompt evaluation report | `Module_02_Prompt_Engineering/reports/prompt_evaluation.md` | Rubric included; record real results after execution |
| Module 03 functional Streamlit LLM chat | `Module_03_LLM_Application/app/app.py` | Implemented; launch and interact with a local model |
| Module 03 configuration, history, errors, token/cost display | Module 03 app + `.env.example` | Implemented; verify model response and error path |
| Module 03 tests and architecture | Module 03 `tests/`, `README.md` | Implemented; run tests |
| Module 04 PDF/TXT RAG, chunk settings, pretrained semantic vectors, vector DB | `Module_04_RAG_System/app/` + local `nomic-embed-text` | Implemented; 768-d Ollama embeddings and ChromaDB; test both file types |
| Module 04 source references, unsupported questions, evaluation | Module 04 app, sample policy, evaluation notebook | UI verified with a semantic paraphrase and an unsupported-question abstention; PDF page metadata has a unit test |
| Module 04 tests and README | Module 04 `tests/`, `README.md` | Implemented; run tests |
| Module 05 LLM-selected tool calling, memory, multi-step tasks | `Module_05_AI_Agents/app/app.py`, `codomax_shared/agent.py` | Live Qwen tool selection and UI calculator/date workflow verified |
| Module 05 three working tools, restrictions, tests | `codomax_shared/tools.py`, Module 05 tests | Implemented; run tests |
| Module 06 integrates LLM, prompts, semantic RAG, native tool calling, memory | `Module_06_Capstone/` | Live semantic retrieval + calculator/search tools and unsupported abstention verified |
| Module 06 tests, architecture, run instructions | Capstone `tests/`, `docs/`, `README.md` | Implemented; run tests |
| Screenshot from actual execution | `Module_06_Capstone/docs/support_copilot_actual.png` | Included from a live local-model run; **manual:** capture any additional module screens requested |
| Demo video | `Module_06_Capstone/docs/demo_video.md` | **Manual:** record and verify playback |
| Final test evidence | Run `python -m pytest -q` | **Verified 2026-12-02:** 29 passed; rerun on submission machine |
| GitHub publication | Root README publishing section | **Manual:** create repo, review exclusions, push, verify visibility |
| Internship portal submission | Codomax portal | **Manual:** upload repository/link, screenshots, video, and requested report |
