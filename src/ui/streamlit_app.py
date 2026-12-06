"""Main Streamlit application for the Deep Cognitive Agent."""
import os
import sys

from dotenv import load_dotenv

# --- CRITICAL PATH FIX ---
# Force Python to recognize the root project folder so it can find 'src'
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, project_root)
# -------------------------

# CRITICAL: Load .env variables cleanly before anything else parses
load_dotenv()

import streamlit as st
from langchain_core.messages import HumanMessage

from src.agents.main_agent import PROVIDER_DEFAULTS, _resolve_provider_config
from src.graph.workflow import create_workflow


def _get_active_provider_info() -> tuple[str, str, str]:
    """Get the active provider name, model, and base URL for display."""
    try:
        base_url, _api_key, model = _resolve_provider_config()
        if base_url == "huggingface":
            return "huggingface", model, "HuggingFace Inference API"
        if base_url == "gemini":
            return "gemini", model, "Google Generative AI (Native)"
        
        # Determine provider from base_url
        provider = "custom"
        for name, defaults in PROVIDER_DEFAULTS.items():
            if base_url.startswith(defaults["base_url"].rstrip("/")):
                provider = name
                break
        return provider, model, base_url
    except ValueError:
        return "unconfigured", "N/A", "N/A"


st.set_page_config(page_title="Deep Cognitive Agent Console", layout="wide")

# Get provider info for display
provider_name, model_name, base_url = _get_active_provider_info()

st.title("🤖 Deep Cognitive Agent Framework")
st.caption(f"Active LLM: **{provider_name.upper()}** — {model_name} ({base_url})")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Show config status in sidebar
with st.sidebar:
    st.header("⚙️ Configuration")
    st.write(f"**Provider:** {provider_name.upper()}")
    st.write(f"**Model:** {model_name}")
    st.write(f"**Endpoint:** {base_url}")
    st.divider()
    st.write("Set in `.env`:")
    st.code("LLM_PROVIDER=groq|gemini|ollama\nLLM_API_KEY=...\nLLM_MODEL=...\nTAVILY_API_KEY=...")

user_task = st.text_area("Enter your multi-agent coordination task:", height=150)

if st.button("Execute Task"):
    if not user_task.strip():
        st.warning("Please specify a prompt task to launch.")
    else:
        try:
            # Validate config by attempting to resolve
            _resolve_provider_config()
        except ValueError as e:
            st.error(str(e))
        else:
            with st.spinner("Compiling Agent Graph Orchestration..."):
                try:
                    workflow = create_workflow()
                    initial_state = {
                        "messages": [HumanMessage(content=user_task)],
                        "iteration_count": 0
                    }
                    
                    result = workflow.invoke(initial_state)
                    final_msg = result["messages"][-1].content
                    st.success("Execution Complete!")
                    st.markdown(final_msg)
                except BaseException as e:  # noqa: BLE001 - catch all to display any execution error
                    st.error(f"Execution Error Encountered: {e!s}")