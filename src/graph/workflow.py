"""LangGraph Workflow definition compilation."""
from langgraph.graph import END, START, StateGraph

from src.agents.main_agent import get_main_tools
from src.graph.nodes import (
    agent_node,
    extract_message_text,
    plan_node,
    process_tools_node,
    synthesize_node,
)
from src.state import AgentState


def router_condition(state: AgentState):
    """Determines if the agent should loop, execute tools, or finish."""
    messages = state.get("messages", [])
    if not messages:
        return "agent"

    last_message = messages[-1]

    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "process_tools"

    text = extract_message_text(last_message)
    if "FINAL REPORT" in text or state.get("iteration_count", 0) > 10:
        return "synthesize"

    return "agent"


def create_workflow():
    """Compiles the state graph workflow machine."""
    workflow = StateGraph(AgentState)
    _ = get_main_tools()

    workflow.add_node("plan", plan_node)
    workflow.add_node("agent", agent_node)
    workflow.add_node("process_tools", process_tools_node)
    workflow.add_node("synthesize", synthesize_node)

    workflow.add_edge(START, "plan")
    workflow.add_edge("plan", "agent")

    workflow.add_conditional_edges(
        "agent",
        router_condition,
        {
            "process_tools": "process_tools",
            "synthesize": "synthesize",
            "agent": "agent",
        },
    )

    workflow.add_edge("process_tools", "agent")
    workflow.add_edge("synthesize", END)

    return workflow.compile()
