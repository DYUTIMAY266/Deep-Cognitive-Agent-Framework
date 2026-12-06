"""LangGraph Workflow definition compilation."""
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from src.agents.main_agent import get_main_tools
from src.graph.nodes import agent_node, plan_node, synthesize_node
from src.state import AgentState


def router_condition(state: AgentState):
    """Determines if the agent should loop, execute tools, or finish."""
    messages = state.get("messages", [])
    if not messages:
        return "agent"
    
    last_message = messages[-1]
    
    # If the LLM decided to call a tool, route to the tool executor
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "process_tools"
        
    # If it's done or taking too long, finish up
    if "FINAL REPORT" in getattr(last_message, "content", "") or state.get("iteration_count", 0) > 10:
        return "synthesize"
        
    return "agent"

def create_workflow():
    """Compiles the state graph workflow machine."""
    # BUG FIX 1: Pass the actual AgentState so LangGraph remembers the messages!
    workflow = StateGraph(AgentState)
    
    # BUG FIX 2: Initialize the real Tool Executor
    tool_node = ToolNode(get_main_tools())
    
    # Register Nodes
    workflow.add_node("plan", plan_node)
    workflow.add_node("agent", agent_node)
    workflow.add_node("process_tools", tool_node) # Wire up the real tools
    workflow.add_node("synthesize", synthesize_node)
    
    # Establish Flow Relationships
    workflow.add_edge(START, "plan")
    workflow.add_edge("plan", "agent")
    
    workflow.add_conditional_edges(
        "agent",
        router_condition,
        {
            "process_tools": "process_tools",
            "synthesize": "synthesize",
            "agent": "agent"
        }
    )
    
    # After a tool runs, it must always go back to the agent to read the results
    workflow.add_edge("process_tools", "agent")
    workflow.add_edge("synthesize", END)
    
    return workflow.compile()