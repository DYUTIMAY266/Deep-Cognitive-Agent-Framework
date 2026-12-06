"""Main supervisor agent implementation with free-tier LLM provider support."""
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
        "api_key_env": None,  # Ollama typically doesn't need an API key
        "model": "qwen2.5:7b",
    },
}


def _resolve_provider_config() -> tuple[str, str, str]:
    """
    Resolve LLM configuration from environment variables.
    
    Priority:
    1. Fully explicit: LLM_BASE_URL + LLM_API_KEY + LLM_MODEL
    2. Provider-based (only if LLM_PROVIDER explicitly set): LLM_PROVIDER + optional overrides
    3. Legacy: OPENAI_BASE_URL + OPENAI_API_KEY (+ MODEL_NAME)
    4. HuggingFace fallback: HUGGINGFACEHUB_API_TOKEN
    
    Returns:
        tuple of (base_url, api_key, model_name)
        For HF, base_url="huggingface"
    """
    # Option 1: Fully explicit configuration (all three required)
    explicit_base_url = os.getenv("LLM_BASE_URL")
    explicit_api_key = os.getenv("LLM_API_KEY")
    explicit_model = os.getenv("LLM_MODEL")
    
    if explicit_base_url and explicit_api_key and explicit_model:
        return explicit_base_url, explicit_api_key, explicit_model
    
    # Option 2: Provider-based (only if LLM_PROVIDER explicitly set)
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
    
    # Option 3: Legacy OpenAI-compatible (backward compat)
    legacy_base_url = os.getenv("OPENAI_BASE_URL")
    legacy_api_key = os.getenv("OPENAI_API_KEY")
    if legacy_base_url and legacy_api_key:
        legacy_model = os.getenv("MODEL_NAME", "gpt-4o-mini")
        return legacy_base_url, legacy_api_key, legacy_model
    
    # Option 4: HuggingFace fallback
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
        "  - Legacy: OPENAI_BASE_URL + OPENAI_API_KEY"
    )


def get_main_llm():
    """Initialize the main reasoning engine with configurable free-tier provider."""
    base_url, api_key, model = _resolve_provider_config()
    
    # Handle HuggingFace special case
    if base_url == "huggingface":
        llm = HuggingFaceEndpoint(
            repo_id=model,
            task="text-generation",
            max_new_tokens=1024,
            do_sample=False,
            huggingfacehub_api_token=api_key,
        )
        return ChatHuggingFace(llm=llm)

    # Handle Gemini natively to preserve thought_signature metadata for Gemini 3 tool calling
    if base_url == "gemini":
        return ChatGoogleGenerativeAI(model=model, google_api_key=api_key)

    # Use ChatOpenAI as generic OpenAI-compatible HTTP client
    return ChatOpenAI(
        model=model,
        base_url=base_url,
        api_key=api_key,
        temperature=0.1,
        max_tokens=4096,
    )


def get_main_tools():
    """Retrieve all tools available to the main agent."""
    from src.tools.delegation import task
    from src.tools.filesystem import ls, read_file, write_file
    from src.tools.planning import update_todo_status, write_todos
    from src.tools.search import tavily_search
    
    return [write_todos, update_todo_status, tavily_search, write_file, read_file, ls, task]