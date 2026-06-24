"""Main supervisor agent implementation using Hugging Face."""
import os
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from src.agents.prompts import MAIN_AGENT_PROMPT

def get_main_llm():
    """Initialize the main reasoning engine using Hugging Face."""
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

def get_main_tools():
    """Retrieve all tools available to the main agent."""
    from src.tools.planning import write_todos, update_todo_status
    from src.tools.search import tavily_search
    from src.tools.filesystem import write_file, read_file, ls
    from src.tools.delegation import task
    
    return [write_todos, update_todo_status, tavily_search, write_file, read_file, ls, task]