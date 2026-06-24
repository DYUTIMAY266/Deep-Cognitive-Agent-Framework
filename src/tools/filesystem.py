"""Virtual file system tools for context management."""
from typing import Dict, Any
from langchain_core.tools import tool

@tool
def write_file(filename: str, content: str) -> str:
    """Write content to a file in the virtual file system to save important findings."""
    if not filename or not content:
        return "Error: Filename and content cannot be empty."
    return f"File System Command Executed: write_file. Target: {filename}"

@tool
def read_file(filename: str) -> str:
    """Read content from a file in the virtual file system."""
    return f"File System Command Executed: read_file. Target: {filename}"

@tool
def ls() -> str:
    """List all files currently saved in the virtual file system."""
    return "File System Command Executed: ls."

def handle_file_operations(state: Dict, tool_call: Dict) -> Dict:
    """Execute file operations against the state dictionary."""
    tool_name = tool_call['name']
    args = tool_call['args']
    files = state.get("files", {})
    
    if tool_name == "write_file":
        filename = args.get("filename")
        files[filename] = args.get("content")
        return {"files": files}
        
    elif tool_name == "read_file":
        filename = args.get("filename")
        content = files.get(filename, f"Error: File '{filename}' not found.")
        return {"messages": [{"role": "tool", "content": content, "tool_call_id": tool_call['id']}]}
        
    elif tool_name == "ls":
        file_list = "\n".join(files.keys()) if files else "No files saved."
        return {"messages": [{"role": "tool", "content": f"Saved files:\n{file_list}", "tool_call_id": tool_call['id']}]}
        
    return {}