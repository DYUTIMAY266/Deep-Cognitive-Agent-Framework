"""Helper functions for the Streamlit UI."""
import streamlit as st

from src.graph.nodes import extract_message_text


def render_todos(todos: list[dict]) -> None:
    """Render the TODO list in Streamlit."""
    if not todos:
        st.info("No active plan items recorded for this run.")
        return

    status_badges = {
        "pending": "[PENDING]",
        "in_progress": "[IN PROGRESS]",
        "completed": "[DONE]",
    }
    for todo in todos:
        badge = status_badges.get(todo.get("status", "pending"), "[PENDING]")
        st.markdown(f"**{todo.get('id', '-')}.** `{badge}` {todo.get('task', '')}")


def render_files(files: dict[str, str]) -> None:
    """Render files saved in the virtual filesystem with download buttons."""
    if not files:
        st.info("No files were written to the virtual workspace during this run.")
        return

    for filename, content in sorted(files.items()):
        with st.expander(f"{filename} ({len(content)} chars)", expanded=True):
            if filename.endswith(".md"):
                st.markdown(content)
            else:
                st.code(content)
            st.download_button(
                label=f"Download {filename}",
                data=content,
                file_name=filename,
                mime="text/markdown" if filename.endswith(".md") else "text/plain",
                key=f"dl_{filename}",
            )


def render_execution_trace(messages: list) -> None:
    """Render a compact step-by-step trace of agent and tool messages."""
    if not messages:
        st.info("No execution messages recorded.")
        return

    for idx, msg in enumerate(messages, start=1):
        role = getattr(msg, "type", msg.__class__.__name__)
        tool_calls = getattr(msg, "tool_calls", None) or []
        text = extract_message_text(msg).strip()

        header = f"Step {idx}: {role.upper()}"
        if tool_calls:
            names = ", ".join(tc.get("name", "unknown") for tc in tool_calls)
            header += f" -> tools: {names}"

        with st.expander(header, expanded=False):
            if tool_calls:
                st.json(tool_calls)
            if text:
                st.markdown(text)
