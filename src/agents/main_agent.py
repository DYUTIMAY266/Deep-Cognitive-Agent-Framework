"""Main supervisor agent with configurable LLM provider support."""
import os

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_openai import ChatOpenAI

PROVIDER_DEFAULTS = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "api_key_env": "GROQ_API_KEY",
        "model": "qwen/qwen3.8-27b",
    },
    "gemini": {
        "base_url": "gemini",
        "api_key_env": "GEMINI_API_KEY",
        "model": "gemini-3.8-flash",
    },
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "api_key_env": None,
        "model": "qwen2.5:7b",
    },
}


def _resolve_provider_config() -> tuple[str, str, str]:
    """Resolve LLM config from environment variables.

    Priority:
    1. Explicit: LLM_BASE_URL + LLM_API_KEY + LLM_MODEL
    2. Provider: LLM_PROVIDER (groq|gemini|ollama) + optional overrides
    3. Legacy: OPENAI_BASE_URL + OPENAI_API_KEY (+ MODEL_NAME)
    4. Fallback: HUGGINGFACEHUB_API_TOKEN

    Returns:
        (base_url, api_key, model). For HF, base_url="huggingface".
    """
    explicit_base_url = os.getenv("LLM_BASE_URL")
    explicit_api_key = os.getenv("LLM_API_KEY")
    explicit_model = os.getenv("LLM_MODEL")

    if explicit_base_url and explicit_api_key and explicit_model:
        return explicit_base_url, explicit_api_key, explicit_model

    provider = os.getenv("LLM_PROVIDER")
    if provider:
        provider = provider.lower()
        if provider in PROVIDER_DEFAULTS:
            defaults = PROVIDER_DEFAULTS[provider]
            base_url = os.getenv("LLM_BASE_URL") or defaults["base_url"]
            api_key_env = defaults["api_key_env"]
            api_key = os.getenv("LLM_API_KEY") or (os.getenv(api_key_env) if api_key_env else "ollama-local")
            model = os.getenv("LLM_MODEL") or defaults["model"]
            return base_url, api_key, model

    legacy_base_url = os.getenv("OPENAI_BASE_URL")
    legacy_api_key = os.getenv("OPENAI_API_KEY")
    if legacy_base_url and legacy_api_key:
        legacy_model = os.getenv("MODEL_NAME") or os.getenv("FAST_MODEL") or "qwen/qwen3.8-27b"
        return legacy_base_url, legacy_api_key, legacy_model

    hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
        os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token
        return "huggingface", hf_token, "Qwen/Qwen2.5-7B-Instruct"

    raise ValueError(
        "No LLM provider configured. Set one of:\n"
        "  - LLM_PROVIDER=groq|gemini|ollama (+ LLM_API_KEY or GROQ_API_KEY/GEMINI_API_KEY)\n"
        "  - LLM_BASE_URL + LLM_API_KEY + LLM_MODEL (custom OpenAI-compatible endpoint)\n"
        "  - HUGGINGFACEHUB_API_TOKEN (for HuggingFace Qwen2.5-7B)\n"
        "  - Legacy: OPENAI_BASE_URL + OPENAI_API_KEY (+ MODEL_NAME or FAST_MODEL)"
    )


def _get_llm_params(model: str, base_url: str, api_key: str, temperature: float = 0.1, max_tokens: int = 4096) -> dict:
    """Get common LLM parameters from environment with defaults."""
    return {
        "model": model,
        "base_url": base_url,
        "api_key": api_key,
        "temperature": float(os.getenv("LLM_TEMPERATURE", str(temperature))),
        "max_tokens": int(os.getenv("MAX_OUTPUT_TOKENS", str(max_tokens))),
    }


def get_main_llm():
    """Initialize the main LLM with configured provider."""
    base_url, api_key, model = _resolve_provider_config()

    if base_url == "huggingface":
        max_new_tokens = int(os.getenv("MAX_OUTPUT_TOKENS", "1024"))
        llm = HuggingFaceEndpoint(
            repo_id=model,
            task="text-generation",
            max_new_tokens=max_new_tokens,
            do_sample=False,
            huggingfacehub_api_token=api_key,
        )
        return ChatHuggingFace(llm=llm)

    if base_url == "gemini":
        return ChatGoogleGenerativeAI(model=model, google_api_key=api_key)

    params = _get_llm_params(model, base_url, api_key)
    return ChatOpenAI(**params)


def get_fast_llm():
    """Initialize a fast/low-latency LLM for guardrails, classification, simple tasks."""
    fast_model = os.getenv("FAST_MODEL")
    if fast_model:
        # Use provider config if LLM_PROVIDER is set, otherwise fall back to explicit/custom
        provider = os.getenv("LLM_PROVIDER")
        if provider and provider.lower() in PROVIDER_DEFAULTS:
            base_url, api_key, _ = _resolve_provider_config()
            params = _get_llm_params(fast_model, base_url, api_key, temperature=0.0, max_tokens=512)
            return ChatOpenAI(**params)
        # Explicit/custom endpoint
        base_url = os.getenv("LLM_BASE_URL") or "https://api.groq.com/openai/v1"
        api_key = os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY") or "ollama-local"
        params = _get_llm_params(fast_model, base_url, api_key, temperature=0.0, max_tokens=512)
        return ChatOpenAI(**params)
    # Fall back to main LLM with low temperature
    return get_main_llm()


def get_reason_llm():
    """Initialize a higher-capability LLM for planning, synthesis, complex reasoning."""
    reason_model = os.getenv("REASON_MODEL")
    if reason_model:
        # Use provider config if LLM_PROVIDER is set, otherwise fall back to explicit/custom
        provider = os.getenv("LLM_PROVIDER")
        if provider and provider.lower() in PROVIDER_DEFAULTS:
            base_url, api_key, _ = _resolve_provider_config()
            params = _get_llm_params(reason_model, base_url, api_key, temperature=0.1, max_tokens=8192)
            return ChatOpenAI(**params)
        # Explicit/custom endpoint
        base_url = os.getenv("LLM_BASE_URL") or "https://api.groq.com/openai/v1"
        api_key = os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY") or "ollama-local"
        params = _get_llm_params(reason_model, base_url, api_key, temperature=0.1, max_tokens=8192)
        return ChatOpenAI(**params)
    # Fall back to main LLM
    return get_main_llm()


def get_main_tools():
    """Tools available to the main agent."""
    from src.tools.delegation import task
    from src.tools.filesystem import ls, read_file, write_file
    from src.tools.planning import update_todo_status, write_todos
    from src.tools.search import tavily_search

    return [write_todos, update_todo_status, tavily_search, write_file, read_file, ls, task]