"""Tests for filesystem tools."""
from src.tools.filesystem import handle_file_operations, ls, read_file, write_file


class TestWriteFileTool:
    """Tests for the write_file tool interface."""

    def test_write_file_returns_confirmation(self):
        """Test that write_file returns confirmation message."""
        result = write_file.invoke({"filename": "test.txt", "content": "Hello World"})
        assert "File System Command Executed: write_file" in result
        assert "Target: test.txt" in result

    def test_write_file_empty_filename_error(self):
        """Test that empty filename returns error."""
        result = write_file.invoke({"filename": "", "content": "Hello"})
        assert "Error: Filename and content cannot be empty" in result

    def test_write_file_empty_content_error(self):
        """Test that empty content returns error."""
        result = write_file.invoke({"filename": "test.txt", "content": ""})
        assert "Error: Filename and content cannot be empty" in result


class TestReadFileTool:
    """Tests for the read_file tool interface."""

    def test_read_file_returns_confirmation(self):
        """Test that read_file returns confirmation message."""
        result = read_file.invoke({"filename": "test.txt"})
        assert "File System Command Executed: read_file" in result
        assert "Target: test.txt" in result


class TestLsTool:
    """Tests for the ls tool interface."""

    def test_ls_returns_confirmation(self):
        """Test that ls returns confirmation message."""
        result = ls.invoke({})
        assert "File System Command Executed: ls" in result


class TestHandleFileOperations:
    """Tests for the handle_file_operations state handler."""

    def test_handle_write_file(self):
        """Test writing a file through state handler."""
        state = {"files": {}}
        tool_call = {
            "name": "write_file",
            "args": {"filename": "test.txt", "content": "Hello World"},
            "id": "call_123"
        }
        result = handle_file_operations(state, tool_call)
        
        assert "files" in result
        assert result["files"]["test.txt"] == "Hello World"

    def test_handle_read_file_exists(self):
        """Test reading an existing file through state handler."""
        state = {"files": {"test.txt": "Hello World"}}
        tool_call = {
            "name": "read_file",
            "args": {"filename": "test.txt"},
            "id": "call_123"
        }
        result = handle_file_operations(state, tool_call)
        
        assert "messages" in result
        assert len(result["messages"]) == 1
        assert result["messages"][0]["content"] == "Hello World"
        assert result["messages"][0]["tool_call_id"] == "call_123"

    def test_handle_read_file_not_found(self):
        """Test reading a non-existent file through state handler."""
        state = {"files": {}}
        tool_call = {
            "name": "read_file",
            "args": {"filename": "nonexistent.txt"},
            "id": "call_123"
        }
        result = handle_file_operations(state, tool_call)
        
        assert "messages" in result
        assert "Error: File 'nonexistent.txt' not found" in result["messages"][0]["content"]

    def test_handle_ls_empty(self):
        """Test listing files when empty."""
        state = {"files": {}}
        tool_call = {"name": "ls", "args": {}, "id": "call_123"}
        result = handle_file_operations(state, tool_call)
        
        assert "messages" in result
        assert "No files saved" in result["messages"][0]["content"]

    def test_handle_ls_with_files(self):
        """Test listing files when files exist."""
        state = {"files": {"file1.txt": "content1", "file2.txt": "content2"}}
        tool_call = {"name": "ls", "args": {}, "id": "call_123"}
        result = handle_file_operations(state, tool_call)
        
        assert "messages" in result
        content = result["messages"][0]["content"]
        assert "file1.txt" in content
        assert "file2.txt" in content

    def test_handle_unknown_tool(self):
        """Test handling unknown tool returns empty dict."""
        state = {"files": {}}
        tool_call = {"name": "unknown_tool", "args": {}, "id": "call_123"}
        result = handle_file_operations(state, tool_call)
        
        assert result == {}