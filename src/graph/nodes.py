"""Graph nodes handling agent and sub-agent execution steps."""
from langchain_core.messages import AIMessage, HumanMessage
from src.agents.main_agent import get_main_llm, get_main_tools

def plan_node(state: dict) -> dict:
    """Initializes the planning phase of the workflow."""
    return {
        "iteration_count": state.get("iteration_count", 0) + 1
    }

def agent_node(state: dict) -> dict:
    """The main supervisor agent node that routes and plans tasks."""
    llm = get_main_llm()
    tools = get_main_tools()
    
    llm_with_tools = llm.bind_tools(tools)
    response = llm_with_tools.invoke(state["messages"])
    
    return {
        "messages": [response],
        "iteration_count": state.get("iteration_count", 0) + 1
    }

def process_tools_node(state: dict) -> dict:
    """Node responsible for handling custom state-altering tools."""
    return state

def synthesize_node(state: dict) -> dict:
    """Node that prompts the model to summarize or compile all results."""
    llm = get_main_llm()
    
    synthesis_prompt = (
        "All tasks in the plan are marked as completed. Please read your previous "
        "findings/files and provide a final, comprehensive markdown report answering "
        "the user's request."
    )
    
    messages = state["messages"] + [HumanMessage(content=synthesis_prompt)]
    response = llm.invoke(messages)
    
    return {
        "messages": [response]
    }