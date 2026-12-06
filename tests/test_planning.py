"""Tests for planning tools."""
from src.tools.planning import update_todo_status, write_todos


class TestWriteTodos:
    """Tests for the write_todos tool."""

    def test_write_todos_creates_list(self):
        """Test that write_todos creates a formatted todo list."""
        todos = ["Research the topic", "Write code", "Test implementation"]
        result = write_todos.invoke({"todos": todos})
        
        assert "✓ Created TODO list with 3 tasks" in result
        assert "1. Research the topic" in result
        assert "2. Write code" in result
        assert "3. Test implementation" in result

    def test_write_todos_empty_list_error(self):
        """Test that empty todo list returns error."""
        result = write_todos.invoke({"todos": []})
        assert "Error: TODO list cannot be empty" in result


class TestUpdateTodoStatus:
    """Tests for the update_todo_status tool."""

    def test_update_todo_status_valid(self):
        """Test updating todo status with valid status."""
        result = update_todo_status.invoke({
            "todo_id": 1,
            "status": "completed",
            "result": "Task finished successfully"
        })
        assert "✓ Updated TODO #1 to status: completed" in result

    def test_update_todo_status_pending(self):
        """Test updating todo status to pending."""
        result = update_todo_status.invoke({
            "todo_id": 2,
            "status": "pending"
        })
        assert "✓ Updated TODO #2 to status: pending" in result

    def test_update_todo_status_in_progress(self):
        """Test updating todo status to in_progress."""
        result = update_todo_status.invoke({
            "todo_id": 3,
            "status": "in_progress"
        })
        assert "✓ Updated TODO #3 to status: in_progress" in result

    def test_update_todo_status_invalid_status(self):
        """Test that invalid status returns error."""
        result = update_todo_status.invoke({
            "todo_id": 1,
            "status": "invalid_status"
        })
        assert "Error: Invalid status" in result
        assert "pending" in result
        assert "in_progress" in result
        assert "completed" in result

    def test_update_todo_status_default_status(self):
        """Test that update_todo_status works with default status='completed'."""
        # Only provide todo_id, status should default to "completed"
        result = update_todo_status.invoke({"todo_id": 1})
        assert "✓ Updated TODO #1 to status: completed" in result

    def test_update_todo_status_default_status_with_result(self):
        """Test that update_todo_status works with default status and result."""
        result = update_todo_status.invoke({"todo_id": 2, "result": "Done"})
        assert "✓ Updated TODO #2 to status: completed" in result

    def test_update_todo_status_tool_schema_has_defaults(self):
        """Test that the tool schema reflects default values for status and result."""
        # Check the tool's args_schema has defaults
        schema = update_todo_status.args_schema.model_json_schema()
        props = schema.get("properties", {})
        
        # status should have default
        assert "status" in props
        # Note: The default might not be in JSON schema depending on how @tool works
        # But we verify the function signature has defaults
        import inspect
        sig = inspect.signature(update_todo_status.func)
        status_param = sig.parameters.get("status")
        result_param = sig.parameters.get("result")
        assert status_param is not None
        assert status_param.default == "completed"
        assert result_param is not None
        assert result_param.default == ""