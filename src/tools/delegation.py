"""Sub-agent delegation tool."""

from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

from src.agents.sub_agents import SUB_AGENTS, get_sub_agent


@tool
def task(agent_name: str, task_description: str) -> str:
    """Delegate a specialized sub-task to an expert sub-agent."""
    if agent_name.lower() not in SUB_AGENTS:
        return f"Error: Unknown sub-agent. Available: {list(SUB_AGENTS.keys())}"
    return f"Delegating task to {agent_name} agent..."


def handle_delegation(state: dict, tool_call: dict) -> dict[str, Any]:
    """Execute the sub-agent and capture its result."""
    agent_name = tool_call["args"].get("agent_name", "")
    task_description = tool_call["args"].get("task_description", "")

    sub_agent = get_sub_agent(agent_name)
    if not sub_agent:
        return {
            "messages": [
                {
                    "role": "tool",
                    "content": f"Failed to load sub-agent: {agent_name}",
                    "tool_call_id": tool_call["id"],
                }
            ]
        }

    try:
        sub_state = {"messages": [HumanMessage(content=task_description)]}
        result = sub_agent.invoke(sub_state)

        # Sub-agents return a list of messages. Get the last AI response.
        final_message = (
            result["messages"][-1].content
            if result.get("messages")
            else "No output from sub-agent."
        )

        return {
            "messages": [
                {
                    "role": "tool",
                    "content": f"Sub-agent '{agent_name}' result:\n{final_message}",
                    "tool_call_id": tool_call["id"],
                }
            ]
        }
    except Exception as e:  # noqa: BLE001 - sub-agent failures are broad; KeyboardInterrupt/SystemExit propagate
        return {
            "messages": [
                {
                    "role": "tool",
                    "content": f"Sub-agent '{agent_name}' error: {e!s}",
                    "tool_call_id": tool_call["id"],
                }
            ]
        }
