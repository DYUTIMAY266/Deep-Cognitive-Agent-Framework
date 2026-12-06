"""Graph nodes handling agent and sub-agent execution steps."""
from langchain_core.messages import HumanMessage

from src.agents.main_agent import get_main_llm, get_main_tools


def invoke_with_tool_retry(llm_with_tools, messages: list, max_retries: int = 3):
    """
    Invoke LLM with bound tools, retrying on tool call validation errors.
    
    Uses HumanMessage for corrective feedback (required for Qwen on Groq which
    ignores mid-conversation SystemMessages).
    
    Catches both "tool call validation failed" and "tool_use_failed" error patterns
    from openai.BadRequestError.
    """
    from openai import BadRequestError
    
    current_messages = messages
    
    for attempt in range(max_retries):
        try:
            return llm_with_tools.invoke(current_messages)
        except BadRequestError as e:
            error_msg = str(e)
            error_lower = error_msg.lower()
            
            # Check for tool validation errors that we can self-heal
            is_validation_error = (
                "tool call validation failed" in error_lower
                or "tool_use_failed" in error_lower
            )
            
            if is_validation_error and attempt < max_retries - 1:
                # Feed corrective feedback as HumanMessage (not SystemMessage)
                # Qwen on Groq ignores mid-conversation SystemMessages
                corrective_msg = (
                    f"Your last tool call failed schema validation: {error_msg}. "
                    "Retry the tool call with ALL required parameters. "
                    "For update_todo_status, you MUST include todo_id (1-indexed integer) "
                    "and status (one of: pending, in_progress, completed)."
                )
                current_messages = current_messages + [HumanMessage(content=corrective_msg)]
                continue
            raise


def plan_node(state: dict) -> dict:
    """Initializes the planning phase of the workflow."""
    return {
        "iteration_count": state.get("iteration_count", 0) + 1
    }


def agent_node(state: dict) -> dict:
    """The main supervisor agent node that routes and plans tasks.
    
    Includes self-healing retry for Groq tool call validation errors (400).
    """
    llm = get_main_llm()
    tools = get_main_tools()
    
    llm_with_tools = llm.bind_tools(tools)
    
    response = invoke_with_tool_retry(llm_with_tools, state["messages"])
    
    return {
        "messages": [response],
        "iteration_count": state.get("iteration_count", 0) + 1
    }


def process_tools_node(state: dict) -> dict:
    """Node responsible for handling custom state-altering tools."""
    return state


def synthesize_node(state: dict) -> dict:
    """Node that prompts the model to summarize or compile all results.
    
    Includes self-healing retry for tool call validation errors.
    """
    llm = get_main_llm()
    
    synthesis_prompt = (
        "All tasks in the plan are marked as completed. Please read your previous "
        "findings/files and provide a final, comprehensive markdown report answering "
        "the user's request."
    )
    
    messages = state["messages"] + [HumanMessage(content=synthesis_prompt)]
    response = invoke_with_tool_retry(llm, messages)  # synthesize uses raw LLM, no tools
    
    return {
        "messages": [response]
    }