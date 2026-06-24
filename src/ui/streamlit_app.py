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
from src.graph.workflow import create_workflow

# ... (the rest of your Streamlit code stays exactly the same)

st.set_page_config(page_title="Deep Cognitive Agent Console", layout="wide")
st.title("🤖 Deep Cognitive Agent Framework (Hugging Face)")

if "messages" not in st.session_state:
    st.session_state.messages = []

user_task = st.text_area("Enter your multi-agent coordination task:", height=150)

if st.button("Execute Task"):
    if not user_task.strip():
        st.warning("Please specify a prompt task to launch.")
    elif not os.getenv("HUGGINGFACEHUB_API_TOKEN"):
        st.error("Missing HUGGINGFACEHUB_API_TOKEN environment configuration.")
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
            except Exception as e:
                st.error(f"Execution Error Encountered: {str(e)}")