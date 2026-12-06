"""Tests for delegation tool."""
from unittest.mock import MagicMock, patch

from src.tools.delegation import SUB_AGENTS, handle_delegation, task


class TestTaskTool:
    """Tests for the task delegation tool interface."""

    def test_task_known_agent(self):
        """Test delegating to a known agent."""
        result = task.invoke({"agent_name": "research", "task_description": "Research AI"})
        assert "Delegating task to research agent" in result

    def test_task_unknown_agent(self):
        """Test delegating to unknown agent returns error."""
        result = task.invoke({"agent_name": "unknown", "task_description": "Do something"})
        assert "Error: Unknown sub-agent" in result
        assert "research" in result
        assert "code" in result


class TestHandleDelegation:
    """Tests for the handle_delegation state handler."""

    @patch("src.tools.delegation.get_sub_agent")
    def test_handle_delegation_success(self, mock_get_sub_agent):
        """Test successful sub-agent delegation."""
        # Create mock sub-agent
        mock_agent = MagicMock()
        mock_agent.invoke.return_value = {
            "messages": [MagicMock(content="Research results: AI is transformative")]
        }
        mock_get_sub_agent.return_value = mock_agent

        state = {}
        tool_call = {
            "name": "task",
            "args": {"agent_name": "research", "task_description": "Research AI"},
            "id": "call_123"
        }
        result = handle_delegation(state, tool_call)

        assert "messages" in result
        assert len(result["messages"]) == 1
        assert "Sub-agent 'research' result" in result["messages"][0]["content"]
        assert "AI is transformative" in result["messages"][0]["content"]
        assert result["messages"][0]["tool_call_id"] == "call_123"
        mock_agent.invoke.assert_called_once()

    @patch("src.tools.delegation.get_sub_agent")
    def test_handle_delegation_agent_not_found(self, mock_get_sub_agent):
        """Test delegation when sub-agent fails to load."""
        mock_get_sub_agent.return_value = None

        state = {}
        tool_call = {
            "name": "task",
            "args": {"agent_name": "research", "task_description": "Research AI"},
            "id": "call_123"
        }
        result = handle_delegation(state, tool_call)

        assert "messages" in result
        assert "Failed to load sub-agent: research" in result["messages"][0]["content"]

    @patch("src.tools.delegation.get_sub_agent")
    def test_handle_delegation_exception(self, mock_get_sub_agent):
        """Test delegation when sub-agent raises exception."""
        mock_agent = MagicMock()
        mock_agent.invoke.side_effect = Exception("API rate limit exceeded")
        mock_get_sub_agent.return_value = mock_agent

        state = {}
        tool_call = {
            "name": "task",
            "args": {"agent_name": "code", "task_description": "Write code"},
            "id": "call_456"
        }
        result = handle_delegation(state, tool_call)

        assert "messages" in result
        assert "Sub-agent 'code' error" in result["messages"][0]["content"]
        assert "API rate limit exceeded" in result["messages"][0]["content"]


class TestSubAgentsDict:
    """Tests for the SUB_AGENTS dictionary."""

    def test_sub_agents_contains_expected_agents(self):
        """Test that SUB_AGENTS has research and code agents."""
        assert "research" in SUB_AGENTS
        assert "code" in SUB_AGENTS
        assert callable(SUB_AGENTS["research"])
        assert callable(SUB_AGENTS["code"])