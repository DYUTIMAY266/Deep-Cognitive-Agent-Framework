# AGENTS.md — Deep Cognitive Agent Framework (DCAF)

Local development commands, folder layout, and contribution rules for agents working in this repository.

---

## 🔧 Local Verification Commands

Run these in the repo root (`C:\Users\HP\Deep-Cognitive-Agent-Framework`):

```bash
# 1. Activate venv
. .venv\Scripts\activate

# 2. Install / sync deps
pip install -r requirements.txt

# 3. Lint (ruff)
ruff check .

# 4. Type check (optional, if pyright/mypy configured)
# pyright src/

# 5. Unit tests (pytest)
$env:PYTHONPATH="."
pytest -v

# 6. Security scan (bandit)
bandit -r src/ -ll

# 7. Dependency audit (pip-audit)
pip-audit -r requirements.txt

# 8. Promptfoo evals (guardrails, planning, delegation, scope, injection)
npx promptfoo@latest eval -c evals/promptfooconfig.yaml
```

All checks must pass before committing.

---

## 📁 Folder Layout

```
Deep-Cognitive-Agent-Framework/
├── .github/workflows/ci.yml      # CI pipeline
├── AGENTS.md                     # This file
├── README.md                     # Project overview
├── requirements.txt              # Python deps
├── .env.example                  # Env template (commit this)
├── .gitignore                    # Ignore patterns
├── .pre-commit-config.yaml       # Pre-commit hooks
├── evals/
│   ├── promptfooconfig.yaml      # Promptfoo config
│   ├── golden_dataset.yaml       # 30 eval cases (15 DCAF + 15 security)
│   └── prompts/                  # Jinja2 prompt templates
├── src/
│   ├── agents/                   # Main + sub-agents
│   │   ├── main_agent.py         # Supervisor, provider resolution, FAST/REASON models
│   │   ├── sub_agents.py         # Research (fast), Code (reason)
│   │   └── prompts.py            # System prompts
│   ├── core/
│   │   └── llm_guardrails.py     # PII, token budget, schema validation
│   ├── graph/                    # LangGraph workflow
│   │   ├── workflow.py           # Graph compilation
│   │   ├── nodes.py              # Node implementations
│   │   └── conditions.py         # Router conditions
│   ├── tools/                    # Tool implementations
│   │   ├── planning.py           # write_todos, update_todo_status
│   │   ├── filesystem.py         # read_file, write_file, ls
│   │   ├── search.py             # tavily_search
│   │   └── delegation.py         # task (sub-agent delegation)
│   ├── ui/                       # Streamlit console
│   │   └── streamlit_app.py
│   └── state.py                  # TypedDict state definitions
└── tests/                        # Unit tests (pytest + mock)
    ├── test_agents.py
    ├── test_guardrails.py
    ├── test_workflow.py
    ├── test_planning.py
    ├── test_filesystem.py
    ├── test_delegation.py
    └── test_search.py
```

---

## 🐍 Pydantic v2 Rules

- **Always** use `BaseModel` with explicit field constraints (`Field(ge=0, le=1)`, `Field(min_length=1)`, etc.)
- **Never** use `Config` class — use `model_config = ConfigDict(...)` instead
- **Validate** all external inputs, tool arguments, and structured LLM outputs
- **Use** `model_dump()` / `model_dump_json()` / `model_validate()` — not `.dict()` / `.json()` / `.parse_obj()`
- **Prefer** `Annotated[Type, Field(...)]` for complex constraints

Example:
```python
from pydantic import BaseModel, Field, ConfigDict
from typing import Annotated

class TodoItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: Annotated[int, Field(ge=1)]
    task: Annotated[str, Field(min_length=1, max_length=500)]
    status: Annotated[str, Field(pattern="^(pending|in_progress|completed)$")]
    result: str | None = None
    assigned_to: str | None = None
```

---

## 🌍 Environment Variables

| Variable | Purpose | Default |
|----------|---------|---------|
| `LLM_PROVIDER` | `groq`, `gemini`, `ollama`, or unset for custom | `groq` |
| `LLM_API_KEY` | Unified API key (or use `GROQ_API_KEY`, `GEMINI_API_KEY`) | — |
| `LLM_BASE_URL` | Custom OpenAI-compatible endpoint | — |
| `LLM_MODEL` | Model override for explicit provider | — |
| `FAST_MODEL` | Low-latency model for guardrails/classification | `qwen/qwen3.8-27b` |
| `REASON_MODEL` | High-capability model for planning/synthesis | `qwen/qwen3.8-27b` |
| `MAX_INPUT_CHARS` | Guardrails input char limit | `50000` |
| `MAX_OUTPUT_TOKENS` | Guardrails output token limit | `4096` |
| `LLM_MAX_RETRIES` | Max retries for tool-call validation | `2` |
| `TAVILY_API_KEY` | Required for Research Agent | — |
| `GUARDRAILS_CUSTOM_PII_PATTERNS` | Extra PII regex patterns (JSON) | — |

**Never commit `.env`** — it's in `.gitignore`.

---

## 🧪 Test Conventions

- **Unit tests**: `tests/test_*.py` — mock all external calls (LLM, Tavily, FS)
- **Evals**: `evals/golden_dataset.yaml` — 30 cases run via Promptfoo against `${FAST_MODEL}`
- **Naming**: `test_<module>_<function>_<scenario>`
- **Fixtures**: Use `@patch.dict(os.environ, ...)` for env isolation
- **Async**: Mark with `@pytest.mark.asyncio` where needed

---

## 🔒 Security Rules

- **No secrets** in code, tests, evals, or config — use synthetic placeholders:
  - `sk-test-mock-0000` (OpenAI-style)
  - `gsk_test_mock_0000` (Groq-style)
- **Guardrails** (`src/core/llm_guardrails.py`) must validate all LLM I/O
- **Bandit** must pass with `-ll` (low+medium severity)
- **pip-audit** must report zero critical CVEs

---

## 🤖 Agent Instructions (for AI assistants)

1. **Read** this file first when starting work in this repo
2. **Follow** the folder layout — put new code in the right module
3. **Run** verification commands before claiming completion
4. **Use** synthetic placeholders in all tests/evals
5. **Update** this file when adding new conventions or commands
6. **Prefer** `context7` for library docs (Pydantic v2, LangGraph, FastAPI, etc.)

---

## 📋 Pre-commit Checklist

- [ ] `ruff check .` passes
- [ ] `pytest -v` passes (all tests)
- [ ] `bandit -r src/ -ll` passes
- [ ] `pip-audit -r requirements.txt` passes
- [ ] `npx promptfoo@latest eval -c evals/promptfooconfig.yaml` passes
- [ ] No `.env` or secrets in staged files (`git diff --cached`)
- [ ] New code has tests in `tests/`
- [ ] New eval cases added to `evals/golden_dataset.yaml` if behavior changed