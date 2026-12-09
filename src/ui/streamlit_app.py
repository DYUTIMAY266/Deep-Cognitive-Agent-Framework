"""Streamlit console for the Deep Cognitive Agent Framework."""
import os
import sys

from dotenv import load_dotenv

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, project_root)

load_dotenv()

import streamlit as st
from langchain_core.messages import HumanMessage

from src.agents.main_agent import PROVIDER_DEFAULTS, _resolve_provider_config
from src.graph.nodes import extract_message_text
from src.graph.workflow import create_workflow
from src.ui.utils.helpers import render_execution_trace, render_files, render_todos


def _get_active_provider_info() -> tuple[str, str, str]:
    """Get active provider name, model, and base URL for display."""
    try:
        base_url, _api_key, model = _resolve_provider_config()
        if base_url == "huggingface":
            return "huggingface", model, "HuggingFace Inference API"
        if base_url == "gemini":
            return "gemini", model, "Google Generative AI (Native)"

        provider = "custom"
        for name, defaults in PROVIDER_DEFAULTS.items():
            if base_url.startswith(defaults["base_url"].rstrip("/")):
                provider = name
                break
        return provider, model, base_url
    except ValueError:
        return "unconfigured", "N/A", "N/A"


st.set_page_config(page_title="Deep Cognitive Agent Console", layout="wide")

provider_name, model_name, base_url = _get_active_provider_info()

st.title("Deep Cognitive Agent Framework")
st.caption(f"Active LLM: **{provider_name.upper()}** — {model_name} ({base_url})")

if "last_result" not in st.session_state:
    st.session_state.last_result = None

with st.sidebar:
    st.header("Configuration")
    st.write(f"**Provider:** {provider_name.upper()}")
    st.write(f"**Model:** {model_name}")
    st.write(f"**Endpoint:** {base_url}")
    st.divider()
    st.write("Set in `.env` or environment variables:")
    st.code("LLM_PROVIDER=groq|gemini|ollama\nLLM_API_KEY=...\nLLM_MODEL=...\nTAVILY_API_KEY=...")

user_task = st.text_area("Enter your multi-agent coordination task:", height=150)

if st.button("Execute Task"):
    if not user_task.strip():
        st.warning("Please specify a prompt task to launch.")
    else:
        try:
            _resolve_provider_config()
        except ValueError as e:
            st.error(str(e))
        else:
            with st.spinner("Running cognitive workflow..."):
                try:
                    workflow = create_workflow()
                    initial_state = {
                        "messages": [HumanMessage(content=user_task)],
                        "todos": [],
                        "current_todo_id": None,
                        "files": {},
                        "iteration_count": 0,
                        "max_iterations": 10,
                        "final_output": None,
                        "user_request": user_task,
                    }
                    st.session_state.last_result = workflow.invoke(initial_state)
                    st.success("Execution Complete!")
                except BaseException as e:  # noqa: BLE001
                    st.error(f"Execution Error: {e!s}")

if st.session_state.last_result:
    result = st.session_state.last_result
    final_msg = result.get("final_output") or extract_message_text(result["messages"][-1])

    tab_report, tab_files, tab_todos, tab_trace = st.tabs(
        ["Final Report", "Virtual Files", "Plan / Todos", "Execution Trace"]
    )
    with tab_report:
        st.markdown(final_msg or "_No text response returned._")
    with tab_files:
        render_files(result.get("files", {}))
    with tab_todos:
        render_todos(result.get("todos", []))
    with tab_trace:
        render_execution_trace(result.get("messages", []))
