"""Specialized sub-agent definitions using Hugging Face."""
import os
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langgraph.prebuilt import create_react_agent
from src.tools.search import tavily_search
from src.agents.prompts import RESEARCH_AGENT_PROMPT, CODE_AGENT_PROMPT

def get_llm():
    """Initialize the LLM for sub-agents."""
    token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if token:
        os.environ["HF_TOKEN"] = token
        os.environ["HUGGINGFACEHUB_API_TOKEN"] = token

    llm = HuggingFaceEndpoint(
        repo_id="Qwen/Qwen2.5-7B-Instruct", 
        task="text-generation",
        max_new_tokens=1024,
        do_sample=False,
        huggingfacehub_api_token=token
    )
    return ChatHuggingFace(llm=llm)

def create_research_agent():
    return create_react_agent(get_llm(), tools=[tavily_search], state_modifier=RESEARCH_AGENT_PROMPT)

def create_code_agent():
    return create_react_agent(get_llm(), tools=[], state_modifier=CODE_AGENT_PROMPT)

SUB_AGENTS = {
    "research": create_research_agent,
    "code": create_code_agent
}

def get_sub_agent(agent_name: str):
    creator = SUB_AGENTS.get(agent_name.lower())
    return creator() if creator else None