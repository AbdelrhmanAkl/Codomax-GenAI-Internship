# Module 05 — AI Agents, Tools & Automation

A lightweight Streamlit agent demonstrates task → provider-native function call → validated allowlisted execution → tool result returned to the model → final response. It supports Ollama and Groq, with three real tools: safe arithmetic (restricted AST; no shell/eval), local date/time, and keyword search over user-supplied text. Multi-step tool calls are capped at three and conversation history is held in Streamlit session state.

## Run and test

From the workspace root:

```powershell
python -m pip install -r Module_05_AI_Agents\requirements.txt
ollama serve
python -m streamlit run Module_05_AI_Agents\app\app.py
python -m pytest Module_05_AI_Agents\tests -q
```

The provider selector initially chooses Groq Cloud; select **Local Ollama** in the sidebar for local-only use.

Demo prompts:

1. `Use the calculator tool to calculate (17 * 23) + 1 and use the date tool to tell me today's date`
2. Put `Refunds are processed within 5 business days.` in searchable notes; ask `Use the search tool to find the refund timeline`
3. `What is 4 ** 3?`

## Safety and architecture

```mermaid
flowchart LR
    U[User task] --> P{Selected provider}
    P -->|Local| O[Ollama native tool selection]
    P -->|Cloud| G[Groq OpenAI-compatible tool selection]
    O --> V
    G --> V
    P --> V[Allowlist + argument validation]
    V --> T1[Safe calculator]
    V --> T2[Local date/time]
    V --> T3[Search provided text]
    T1 --> R[Tool results]
    T2 --> R
    T3 --> R
    R --> M[Provider-compatible tool results returned to model]
    H[Recent session memory] --> M
    M --> A[Response and visible plan]
```

The provider-native protocol is used for tool calls: Ollama receives `tool_name` tool messages, while Groq receives OpenAI-compatible `tool_call_id`, `name`, `role=tool` messages. Application code validates function names and arguments before dispatch and continues for at most three tool calls. There is no shell, arbitrary code execution, database write, or external network tool. Search only reads text supplied in the UI. The UI displays tool calls/results, not hidden chain-of-thought.
