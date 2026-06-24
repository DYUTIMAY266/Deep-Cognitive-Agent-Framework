"""Planning tools for task decomposition"""
from typing import List, Dict
from langchain_core.tools import tool

@tool
def write_todos(todos: List[str]) -> str:
    """
    Create a structured TODO list from a complex task.
    
    Args:
        todos: List of sub-task descriptions
        
    Returns:
        Confirmation message with the created TODO list
    """
    if not todos:
        return "Error: TODO list cannot be empty"
        
    # Format the TODO list
    formatted_todos = "\n".join([f"{i+1}. {task}" for i, task in enumerate(todos)])
    return f"✓ Created TODO list with {len(todos)} tasks:\n{formatted_todos}"

@tool
def update_todo_status(todo_id: int, status: str, result: str = "") -> str:
    """
    Update the status of a specific TODO item.
    
    Args:
        todo_id: ID of the TODO item (1-indexed)
        status: New status ("pending", "in_progress", "completed")
        result: Optional result or notes from completing the task
        
    Returns:
        Confirmation message
    """
    valid_statuses = ["pending", "in_progress", "completed"]
    
    if status not in valid_statuses:
        return f"Error: Invalid status. Must be one of {valid_statuses}"
        
    return f"✓ Updated TODO #{todo_id} to status: {status}"