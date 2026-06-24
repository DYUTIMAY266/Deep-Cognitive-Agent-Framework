"""State definitions for the Deep Cognitive Agent"""
from typing import Annotated, TypedDict, List, Dict, Optional
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage

class TodoItem(TypedDict):
    """Individual TODO item"""
    id: int
    task: str
    status: str  # "pending", "in_progress", "completed"
    result: Optional[str]
    assigned_to: Optional[str]  # None for main agent, or sub-agent name

class AgentState(TypedDict):
    """
    Main state for the cognitive agent
    This state is shared across all nodes in the graph
    """
    # Message history
    messages: Annotated[List[BaseMessage], add_messages]
    
    # Planning
    todos: List[TodoItem]
    current_todo_id: Optional[int]
    
    # Virtual file system
    files: Dict[str, str]  # filename -> content
    
    # Execution tracking
    iteration_count: int
    max_iterations: int
    
    # Final output
    final_output: Optional[str]
    
    # User request
    user_request: str