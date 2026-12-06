![CI](https://github.com/DYUTIMAY266/Deep-Cognitive-Agent-Framework/actions/workflows/ci.yml/badge.svg)

# Deep Cognitive Agent Framework

A multi-agent orchestration system built with LangGraph. Supports configurable LLM providers (Groq, Google Gemini, Ollama, custom OpenAI-compatible endpoints, Hugging Face) with native Gemini 3 support via `ChatGoogleGenerativeAI` for `thought_signature` preservation in multi-turn tool calling.

## Architecture

Event-driven state machine managed by LangGraph with persistent memory:

```
START → Plan Node → Agent Node ↔ Router → Tool/Sub-agent Node → Synthesize Node → END
```

**Nodes:**
- **Plan Node** — Decomposes objectives into tracked TODO items
- **Agent Node** — Central coordinator; delegates to research, code, or tool execution
- **Router** — Routes `tool_calls` to tool execution or continues the agent loop
- **Synthesize Node** — Compiles workspace artifacts and logs into final output

**Sub-agents:**
- Research Agent — Web-grounded search via Tavily
- Code Agent — Python code generation and file operations

## Quickstart

```bash
# 1. Configure environment
cp .env.example .env
# Edit .env with your keys:
#   LLM_PROVIDER=gemini|groq|ollama|custom
#   LLM_API_KEY=... (or GROQ_API_KEY, GEMINI_API_KEY)
#   TAVILY_API_KEY=...

# 2. Install dependencies
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

# 3. Run tests
$env:PYTHONPATH="."
pytest -v

# 4. Launch Streamlit UI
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

Priority order: explicit `LLM_BASE_URL` + `LLM_API_KEY` + `LLM_MODEL` → `LLM_PROVIDER` → legacy `OPENAI_BASE_URL` + `OPENAI_API_KEY` → `HUGGINGFACEHUB_API_TOKEN`.

## Running Tests

```bash
$env:PYTHONPATH="."
.\.venv\Scripts\pytest -v        # all 71 tests
.\.venv\Scripts\ruff check .      # lint
.\.venv\Scripts\bandit -r src/    # security
```

## Project Structure

```
src/
  agents/         # Main supervisor + sub-agents (research, code)
  graph/          # LangGraph workflow definition
  tools/          # Search, filesystem, planning, delegation tools
  ui/             # Streamlit console
tests/            # Unit tests (pytest + mock)
```