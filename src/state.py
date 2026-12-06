"""State definitions for the Deep Cognitive Agent"""
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class TodoItem(TypedDict):
    """Individual TODO item"""
    id: int
    task: str
    status: str  # "pending", "in_progress", "completed"
    result: str | None
    assigned_to: str | None  # None for main agent, or sub-agent name

class AgentState(TypedDict):
    """
    Main state for the cognitive agent
    This state is shared across all nodes in the graph
    """
    # Message history
    messages: Annotated[list[BaseMessage], add_messages]
    
    # Planning
    todos: list[TodoItem]
    current_todo_id: int | None
    
    # Virtual file system
    files: dict[str, str]  # filename -> content
    
    # Execution tracking
    iteration_count: int
    max_iterations: int
    
    # Final output
    final_output: str | None
    
    # User request
    user_request: str