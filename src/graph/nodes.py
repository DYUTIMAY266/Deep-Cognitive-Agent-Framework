"""Graph nodes handling agent and sub-agent execution steps."""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.prebuilt import ToolNode

from src.agents.main_agent import get_main_llm, get_main_tools
from src.tools.delegation import handle_delegation


def extract_message_text(message) -> str:
    """Safely extract plain text from a LangChain message (str or Gemini block list)."""
    if message is None:
        return ""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(p for p in parts if p)
    return str(content)


def invoke_with_tool_retry(llm_with_tools, messages: list, max_retries: int = 3):
    """
    Invoke LLM with bound tools, retrying on tool call validation errors.

    Uses HumanMessage for corrective feedback (required for Qwen on Groq which
    ignores mid-conversation SystemMessages).

    Catches both "tool call validation failed" and "tool_use_failed" error patterns
    from openai.BadRequestError.
    """
    from openai import BadRequestError

    current_messages = list(messages)

    for attempt in range(max_retries):
        try:
            return llm_with_tools.invoke(current_messages)
        except BadRequestError as e:
            error_msg = str(e)
            error_lower = error_msg.lower()

            is_validation_error = (
                "tool call validation failed" in error_lower
                or "tool_use_failed" in error_lower
            )

            if is_validation_error and attempt < max_retries - 1:
                corrective_msg = (
                    f"Your last tool call failed schema validation: {error_msg}. "
                    "Retry the tool call with ALL required parameters. "
                    "For update_todo_status, you MUST include todo_id (1-indexed integer) "
                    "and status (one of: pending, in_progress, completed)."
                )
                current_messages = current_messages + [
                    HumanMessage(content=corrective_msg)
                ]
                continue
            raise


def plan_node(state: dict) -> dict:
    """Initializes the planning phase of the workflow."""
    return {"iteration_count": state.get("iteration_count", 0) + 1}


def agent_node(state: dict) -> dict:
    """The main supervisor agent node that routes and plans tasks.

    Includes self-healing retry for Groq tool call validation errors (400) and
    prevents trailing AIMessage prefill errors on native Gemini models.
    """
    llm = get_main_llm()
    tools = get_main_tools()

    llm_with_tools = llm.bind_tools(tools)

    messages = list(state["messages"])
    if (
        messages
        and isinstance(messages[-1], AIMessage)
        and not getattr(messages[-1], "tool_calls", None)
    ):
        messages.append(
            HumanMessage(
                content=(
                    "Continue executing the next required step. If all tasks are complete, "
                    "respond with 'FINAL REPORT' followed by your complete answer."
                )
            )
        )

    response = invoke_with_tool_retry(llm_with_tools, messages)

    return {
        "messages": [response],
        "iteration_count": state.get("iteration_count", 0) + 1,
    }


def process_tools_node(state: dict) -> dict:
    """Execute tool calls, persisting virtual filesystem and TODO state."""
    messages = state.get("messages", [])
    if not messages:
        return {}

    last_message = messages[-1]
    tool_calls = getattr(last_message, "tool_calls", None) or []
    if not tool_calls:
        return {}

    files = dict(state.get("files", {}))
    todos = [dict(todo) for todo in state.get("todos", [])]
    fs_tools = {"write_file", "read_file", "ls"}
    state_tools = {"write_todos", "update_todo_status", "task"}
    out_messages: list[ToolMessage] = []
    other_calls = []

    for tc in tool_calls:
        name = tc.get("name")
        args = tc.get("args", {}) or {}
        call_id = tc.get("id", "")

        if name == "write_file":
            filename = args.get("filename", "")
            content = args.get("content", "")
            if not filename or not content:
                out_messages.append(
                    ToolMessage(
                        content="Error: Filename and content cannot be empty.",
                        tool_call_id=call_id,
                        name=name,
                    )
                )
            else:
                files[filename] = content
                out_messages.append(
                    ToolMessage(
                        content=f"Successfully wrote {len(content)} characters to '{filename}'.",
                        tool_call_id=call_id,
                        name=name,
                    )
                )
        elif name == "read_file":
            filename = args.get("filename", "")
            content = files.get(filename, f"Error: File '{filename}' not found.")
            out_messages.append(
                ToolMessage(content=content, tool_call_id=call_id, name=name)
            )
        elif name == "ls":
            file_list = "\n".join(sorted(files.keys())) if files else "No files saved."
            out_messages.append(
                ToolMessage(
                    content=f"Saved files:\n{file_list}",
                    tool_call_id=call_id,
                    name=name,
                )
            )
        elif name == "write_todos":
            new_todos = args.get("todos", [])
            if not new_todos:
                out_messages.append(
                    ToolMessage(
                        content="Error: TODO list cannot be empty.",
                        tool_call_id=call_id,
                        name=name,
                    )
                )
            else:
                todos = [
                    {
                        "id": i + 1,
                        "task": task,
                        "status": "pending",
                        "result": None,
                        "assigned_to": None,
                    }
                    for i, task in enumerate(new_todos)
                ]
                out_messages.append(
                    ToolMessage(
                        content=f"Created TODO list with {len(todos)} tasks.",
                        tool_call_id=call_id,
                        name=name,
                    )
                )
        elif name == "update_todo_status":
            todo_id = args.get("todo_id")
            status = args.get("status", "completed")
            result = args.get("result", "")
            valid_statuses = ["pending", "in_progress", "completed"]
            if status not in valid_statuses:
                out_messages.append(
                    ToolMessage(
                        content=f"Error: Invalid status '{status}'. Must be one of {valid_statuses}.",
                        tool_call_id=call_id,
                        name=name,
                    )
                )
            else:
                updated = False
                for todo in todos:
                    if todo.get("id") == todo_id:
                        todo["status"] = status
                        if result:
                            todo["result"] = result
                        updated = True
                        break
                if updated:
                    out_messages.append(
                        ToolMessage(
                            content=f"Updated TODO #{todo_id} to status: {status}",
                            tool_call_id=call_id,
                            name=name,
                        )
                    )
                else:
                    out_messages.append(
                        ToolMessage(
                            content=f"Error: TODO #{todo_id} not found.",
                            tool_call_id=call_id,
                            name=name,
                        )
                    )
        elif name == "task":
            delegation_result = handle_delegation(state, tc)
            for m in delegation_result.get("messages", []):
                out_messages.append(
                    ToolMessage(
                        content=m.get("content", ""),
                        tool_call_id=call_id,
                        name=name,
                    )
                )
        elif name not in fs_tools and name not in state_tools:
            other_calls.append(tc)

    if other_calls:
        proxy_msg = AIMessage(content="", tool_calls=other_calls)
        tool_result = ToolNode(get_main_tools()).invoke({"messages": [proxy_msg]})
        out_messages.extend(tool_result.get("messages", []))

    return {
        "messages": out_messages,
        "files": files,
        "todos": todos,
    }


def synthesize_node(state: dict) -> dict:
    """Node that prompts the model to summarize or compile all results."""
    llm = get_main_llm()

    files = state.get("files", {})
    file_context = ""
    if files:
        file_list = ", ".join(sorted(files.keys()))
        file_context = f" Available virtual workspace files: {file_list}."

    synthesis_prompt = (
        "All tasks in the plan are marked as completed. Please review your previous "
        f"findings and provide a final, comprehensive markdown report answering "
        f"the user's request.{file_context}"
    )

    messages = list(state["messages"]) + [HumanMessage(content=synthesis_prompt)]
    response = invoke_with_tool_retry(llm, messages)

    return {
        "messages": [response],
        "final_output": extract_message_text(response),
    }
