"""Specialized sub-agent definitions with configurable LLM provider support."""

from langgraph.prebuilt import create_react_agent

from src.agents.main_agent import get_fast_llm, get_reason_llm
from src.agents.prompts import CODE_AGENT_PROMPT, RESEARCH_AGENT_PROMPT
from src.tools.search import tavily_search


def get_research_llm():
    """Initialize the LLM for research agent (uses FAST_MODEL for low-latency search)."""
    return get_fast_llm()


def get_code_llm():
    """Initialize the LLM for code agent (uses REASON_MODEL for complex reasoning)."""
    return get_reason_llm()


def create_research_agent():
    return create_react_agent(get_research_llm(), tools=[tavily_search], prompt=RESEARCH_AGENT_PROMPT)


def create_code_agent():
    return create_react_agent(get_code_llm(), tools=[], prompt=CODE_AGENT_PROMPT)


SUB_AGENTS = {
    "research": create_research_agent,
    "code": create_code_agent,
}


def get_sub_agent(agent_name: str):
    creator = SUB_AGENTS.get(agent_name.lower())
    return creator() if creator else None