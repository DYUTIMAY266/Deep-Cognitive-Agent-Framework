"""Planning tools for task decomposition"""
from typing import Annotated

from langchain_core.tools import tool
from pydantic import Field


@tool
def write_todos(todos: list[str]) -> str:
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
def update_todo_status(
    todo_id: Annotated[int, Field(description="ID of the TODO item (1-indexed, from write_todos output)")],
    status: Annotated[
        str,
        Field(description="New status: must be one of 'pending', 'in_progress', 'completed'"),
    ] = "completed",
    result: Annotated[str, Field(description="Optional result or notes from completing the task")] = "",
) -> str:
    """
    Update the status of a specific TODO item.
    
    Args:
        todo_id: ID of the TODO item (1-indexed, from write_todos output)
        status: New status - must be one of "pending", "in_progress", "completed" (default: "completed")
        result: Optional result or notes from completing the task
        
    Returns:
        Confirmation message
    
    Example:
        update_todo_status(todo_id=1, status="completed")
    """
    valid_statuses = ["pending", "in_progress", "completed"]
    
    if status not in valid_statuses:
        return f"Error: Invalid status '{status}'. Must be one of {valid_statuses}"
        
    return f"✓ Updated TODO #{todo_id} to status: {status}"