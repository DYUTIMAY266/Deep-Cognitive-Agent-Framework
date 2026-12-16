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

## Provider Configuration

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

## Project Structure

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

## License

MIT