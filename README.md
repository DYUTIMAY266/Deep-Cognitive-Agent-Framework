![CI](https://github.com/DYUTIMAY266/Deep-Cognitive-Agent-Framework/actions/workflows/ci.yml/badge.svg)

# Deep Cognitive Agent Framework

A multi-agent orchestration system built with LangGraph. Supports configurable LLM providers (Groq, Google Gemini, Ollama, custom OpenAI-compatible endpoints, Hugging Face) with native Gemini 3 support via `ChatGoogleGenerativeAI` for `thought_signature` preservation in multi-turn tool calling.

## Architecture

Event-driven state machine managed by LangGraph with persistent memory:

```mermaid
flowchart TD
    START --> PLAN[Plan Node]
    PLAN --> AGENT[Agent Node]
    AGENT -->|tool_calls| ROUTER{Router}
    ROUTER -->|execute| TOOLS[Tool/Sub-agent Node]
    ROUTER -->|continue| AGENT
    TOOLS --> AGENT
    AGENT -->|FINAL REPORT| SYNTH[Synthesize Node]
    SYNTH --> END
```

**Nodes:**
- **Plan Node** - Decomposes objectives into tracked TODO items
- **Agent Node** - Central coordinator; delegates to research, code, or tool execution
- **Router** - Routes `tool_calls` to tool execution or continues the agent loop
- **Synthesize Node** - Compiles workspace artifacts and logs into final output

**Sub-agents:**
- Research Agent - Web-grounded search via Tavily
- Code Agent - Python code generation and file operations

## Quickstart (3 Steps)

```bash
# 1. Configure environment
cp .env.example .env
# Edit .env with your keys:
#   LLM_PROVIDER=gemini|groq|ollama|custom
#   LLM_API_KEY=... (or GROQ_API_KEY, GEMINI_API_KEY)
#   TAVILY_API_KEY=...

# 2. Install & verify
python -m venv .venv
. .venv\Scripts\activate
pip install -r requirements.txt
$env:PYTHONPATH="."
pytest -v          # unit tests
ruff check .       # lint
bandit -r src -ll  # security
pip-audit          # deps

# 3. Run
streamlit run src/ui/streamlit_app.py
```

## Verified CLI Output (no LLM keys required)

The following commands run offline (no API keys required) and were verified against this repository:

```powershell
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m pytest -q
```

```
All checks passed!
........................................................................ [ 58%]
....................................................                     [ 100%]
124 passed in 5.13s
```

The lint and test suites pass cleanly; live agent execution requires configured LLM provider keys (see Model Routing & Configuration).

## Model Routing & Configuration

| Provider | `LLM_PROVIDER` | Default Model | Notes |
|----------|----------------|---------------|-------|
| Google Gemini (native) | `gemini` | `gemini-3.8-flash` | Uses `ChatGoogleGenerativeAI`; preserves `thought_signature` for multi-turn tool calling |
| Groq | `groq` | `qwen/qwen3.8-27b` | OpenAI-compatible endpoint |
| Ollama | `ollama` | `qwen2.5:7b` | Local inference, no API key required |
| Custom OpenAI-compatible | *unset* | *required via `LLM_MODEL`* | Set `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` |
| Hugging Face (fallback) | *unset* | `Qwen/Qwen2.5-7B-Instruct` | Requires `HUGGINGFACEHUB_API_TOKEN` |

Priority order: explicit `LLM_BASE_URL` + `LLM_API_KEY` + `LLM_MODEL` -> `LLM_PROVIDER` -> legacy `OPENAI_BASE_URL` + `OPENAI_API_KEY` -> `HUGGINGFACEHUB_API_TOKEN`.

### Model Aliases (FAST / REASON)

| Variable | Purpose | Default |
|----------|---------|---------|
| `FAST_MODEL` | Low-latency model for guardrails, classification, simple tasks | `qwen/qwen3.8-27b` |
| `REASON_MODEL` | Higher-capability model for planning, synthesis, complex reasoning | `qwen/qwen3.8-27b` |

## Guardrails & Evals

- **Input/Output Guardrails** (`src/core/llm_guardrails.py`): PII detection, token budgeting, schema validation
- **Promptfoo Evals** (`evals/`): 30 test cases covering guardrails, planning, delegation, synthesis, prompt injection, secret exfiltration, scope boundaries
- Run evals: `npx promptfoo@latest eval -c evals/promptfooconfig.yaml`

## Running Tests

```bash
$env:PYTHONPATH="."
. .venv\Scripts\pytest -v        # all tests
. .venv\Scripts\ruff check .      # lint
. .venv\Scripts\bandit -r src/    # security
. .venv\Scripts\pip-audit         # deps
npx promptfoo@latest eval -c evals/promptfooconfig.yaml  # evals
```

## Repository Layout

```
src/
  agents/         # Main supervisor + sub-agents (research, code)
  core/           # Guardrails (PII, tokens, schemas)
  graph/          # LangGraph workflow definition
  tools/          # Search, filesystem, planning, delegation tools
  ui/             # Streamlit console
tests/            # Unit tests (pytest + mock)
evals/            # Promptfoo evals (golden_dataset.yaml + prompts/)
```

## Design Decisions & Known Limitations

**Design decisions (grounded in observed code):**
- **LangGraph state machine**: The workflow (`plan → agent → process_tools → synthesize`) is compiled as a LangGraph `StateGraph` with conditional retry routing, so each stage is a discrete, observable node.
- **Configurable LLM routing**: Provider selection via `LLM_PROVIDER` (groq/gemini/ollama) or explicit `LLM_BASE_URL`/`LLM_API_KEY`/`LLM_MODEL`, with `FAST_MODEL`/`REASON_MODEL` aliases for low-latency vs complex-reasoning calls.
- **Guardrails-first**: PII/secret redaction, token budgeting, and structured-output validation with markdown repair live in `src/core/llm_guardrails.py`.
- **Real tool state**: `write_file`/`read_file`/`ls` mutate the in-memory virtual filesystem; `write_todos`/`update_todo_status` mutate the TODO list; `task` delegates to sub-agents via `handle_delegation` — all executed in `process_tools_node`, not stubbed.

**Known limitations (observed):**
- **Live execution requires LLM keys**: Dry-run/mock paths are tested offline, but the agent itself needs a configured provider (Groq/Gemini/Ollama/custom/HF) to perform real research or code generation.
- **In-memory state only**: The virtual filesystem and TODO list live in LangGraph state for the duration of a run; there is no persistent disk-backed store for artifacts across runs.
- **Sub-agent delegation surface**: The `task()` tool delegates to research/code sub-agents whose results depend on the configured LLM provider; delegation failures are surfaced as tool errors rather than silently swallowed.

## License

MIT