"""Conditional edge logic for routing."""
from typing import Literal

from src.state import AgentState


def should_continue(state: AgentState) -> Literal["agent", "synthesize", "end"]:
    """Determines if the agent should continue executing tasks, synthesize, or end."""
    # Safety catch for infinite loops
    if state.get("iteration_count", 0) >= state.get("max_iterations", 30):
        return "end"
        
    todos = state.get("todos", [])
    if not todos:
        return "agent" # Keep going to establish the initial plan
        
    all_completed = all(todo["status"] == "completed" for todo in todos)
    if all_completed:
        # Check if we've already synthesized to prevent an infinite loop
        last_msg = state["messages"][-1].content if state["messages"] else ""
        if "All tasks are complete" in str(last_msg):
            return "agent" # Let the agent generate the final response
        return "synthesize"
        
    return "agent"

def route_after_agent(state: AgentState) -> Literal["process_tools", "check_status"]:
    """Routes based on whether the agent invoked tools."""
    last_message = state["messages"][-1]
    
    # If the LLM decided it needs to use a tool, route to tool processing
    if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
        return "process_tools"
        
    # Otherwise, check if we are done
    return "check_status"