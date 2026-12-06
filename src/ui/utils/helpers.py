"""Helper functions for the Streamlit UI."""
import streamlit as st


def render_todos(todos):
    """Render the TODO list nicely in Streamlit."""
    if not todos:
        st.info("No active plan yet.")
        return
        
    for todo in todos:
        status_icon = "⏳" if todo['status'] == "pending" else "🔄" if todo['status'] == "in_progress" else "✅"
        st.markdown(f"**{todo['id']}.** {status_icon} {todo['task']}")

def render_files(state):
    """Render the virtual file system."""
    # Assuming files are stored in state or a local directory
    st.markdown("### 📁 Virtual File System")
    st.info("File rendering logic goes here based on your filesystem implementation.")