"""Specialized sub-agent definitions with free-tier LLM provider support."""

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

from src.agents.main_agent import _resolve_provider_config
from src.agents.prompts import CODE_AGENT_PROMPT, RESEARCH_AGENT_PROMPT
from src.tools.search import tavily_search


def get_llm():
    """Initialize the LLM for sub-agents with configurable free-tier provider."""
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


def create_research_agent():
    return create_react_agent(get_llm(), tools=[tavily_search], prompt=RESEARCH_AGENT_PROMPT)


def create_code_agent():
    return create_react_agent(get_llm(), tools=[], prompt=CODE_AGENT_PROMPT)


SUB_AGENTS = {
    "research": create_research_agent,
    "code": create_code_agent
}


def get_sub_agent(agent_name: str):
    creator = SUB_AGENTS.get(agent_name.lower())
    return creator() if creator else None