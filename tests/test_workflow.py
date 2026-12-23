"""Tests for the LangGraph workflow."""

from unittest.mock import MagicMock, patch

from langchain_core.messages import HumanMessage

from src.graph.conditions import route_after_agent, should_continue
from src.graph.workflow import create_workflow, router_condition


class TestRouterCondition:
    """Tests for the router_condition function."""

    def test_router_no_messages(self):
        """Test router with no messages returns agent."""
        state = {"messages": []}
        result = router_condition(state)
        assert result == "agent"

    def test_router_tool_calls(self):
        """Test router with tool calls returns process_tools."""
        mock_message = MagicMock()
        mock_message.tool_calls = [{"name": "write_file"}]
        state = {"messages": [mock_message]}
        result = router_condition(state)
        assert result == "process_tools"

    def test_router_final_report(self):
        """Test router with FINAL REPORT returns synthesize."""
        mock_message = MagicMock()
        mock_message.tool_calls = []
        mock_message.content = "FINAL REPORT: Task completed"
        state = {"messages": [mock_message], "iteration_count": 5}
        result = router_condition(state)
        assert result == "synthesize"

    def test_router_max_iterations(self):
        """Test router with max iterations returns synthesize."""
        mock_message = MagicMock()
        mock_message.tool_calls = []
        mock_message.content = "Still working"
        state = {"messages": [mock_message], "iteration_count": 15}
        result = router_condition(state)
        assert result == "synthesize"

    def test_router_continue_agent(self):
        """Test router continues to agent by default."""
        mock_message = MagicMock()
        mock_message.tool_calls = []
        mock_message.content = "Working on task"
        state = {"messages": [mock_message], "iteration_count": 3}
        result = router_condition(state)
        assert result == "agent"


class TestShouldContinue:
    """Tests for the should_continue condition."""

    def test_should_continue_max_iterations(self):
        """Test stops at max iterations."""
        state = {
            "iteration_count": 30,
            "max_iterations": 30,
            "messages": [HumanMessage(content="test")],
        }
        result = should_continue(state)
        assert result == "end"

    def test_should_continue_no_todos(self):
        """Test continues when no todos."""
        state = {
            "iteration_count": 1,
            "max_iterations": 30,
            "todos": [],
            "messages": [HumanMessage(content="test")],
        }
        result = should_continue(state)
        assert result == "agent"

    def test_should_continue_all_completed(self):
        """Test synthesizes when all todos completed."""
        state = {
            "iteration_count": 5,
            "max_iterations": 30,
            "todos": [
                {"id": 1, "task": "Task 1", "status": "completed"},
                {"id": 2, "task": "Task 2", "status": "completed"},
            ],
            "messages": [HumanMessage(content="All tasks done")],
        }
        result = should_continue(state)
        assert result == "synthesize"

    def test_should_continue_not_all_completed(self):
        """Test continues when not all todos completed."""
        state = {
            "iteration_count": 5,
            "max_iterations": 30,
            "todos": [
                {"id": 1, "task": "Task 1", "status": "completed"},
                {"id": 2, "task": "Task 2", "status": "in_progress"},
            ],
            "messages": [HumanMessage(content="Working")],
        }
        result = should_continue(state)
        assert result == "agent"

    def test_should_continue_prevent_infinite_synthesize(self):
        """Test prevents infinite synthesize loop."""
        state = {
            "iteration_count": 5,
            "max_iterations": 30,
            "todos": [{"id": 1, "task": "Task 1", "status": "completed"}],
            "messages": [HumanMessage(content="All tasks are complete")],
        }
        result = should_continue(state)
        assert result == "agent"


class TestRouteAfterAgent:
    """Tests for the route_after_agent condition."""

    def test_route_tool_calls(self):
        """Test routes to process_tools when tool calls present."""
        mock_message = MagicMock()
        mock_message.tool_calls = [{"name": "tavily_search"}]
        state = {"messages": [mock_message]}
        result = route_after_agent(state)
        assert result == "process_tools"

    def test_route_no_tool_calls(self):
        """Test routes to check_status when no tool calls."""
        mock_message = MagicMock()
        mock_message.tool_calls = []
        state = {"messages": [mock_message]}
        result = route_after_agent(state)
        assert result == "check_status"


class TestWorkflowCompilation:
    """Tests for workflow compilation."""

    @patch("src.graph.workflow.get_main_tools")
    def test_create_workflow_compiles(self, mock_get_tools):
        """Test that workflow compiles without errors."""
        mock_get_tools.return_value = []

        workflow = create_workflow()

        assert workflow is not None
        # Check that the graph has expected nodes
        graph = workflow.get_graph()
        node_names = [node for node in graph.nodes]
        assert "plan" in node_names
        assert "agent" in node_names
        assert "process_tools" in node_names
        assert "synthesize" in node_names


class TestAgentNodeRetry:
    """Tests for agent node self-healing retry on tool validation errors."""

    @patch("src.graph.nodes.get_main_llm")
    @patch("src.graph.nodes.get_main_tools")
    def test_agent_node_retries_on_tool_validation_error(
        self, mock_get_tools, mock_get_llm
    ):
        """Test agent node retries and recovers from tool call validation failure."""
        from openai import BadRequestError

        from src.graph.nodes import agent_node

        # Setup mock LLM that fails twice then succeeds
        mock_llm = MagicMock()
        mock_get_llm.return_value = mock_llm
        mock_get_tools.return_value = []

        # First call: tool validation error (missing todo_id)
        # Second call: another tool validation error
        # Third call: success
        mock_response_success = MagicMock()
        mock_response_success.tool_calls = []
        mock_response_success.content = "Done"

        mock_llm.bind_tools.return_value.invoke.side_effect = [
            BadRequestError(
                "tool call validation failed: missing properties: 'todo_id'",
                response=MagicMock(status_code=400),
                body={},
            ),
            BadRequestError(
                "tool call validation failed: missing properties: 'todo_id'",
                response=MagicMock(status_code=400),
                body={},
            ),
            mock_response_success,
        ]

        state = {"messages": [HumanMessage(content="Test task")], "iteration_count": 0}

        result = agent_node(state)

        # Should have retried 3 times and succeeded
        assert mock_llm.bind_tools.return_value.invoke.call_count == 3
        assert result["messages"][0] == mock_response_success

    @patch("src.graph.nodes.get_main_llm")
    @patch("src.graph.nodes.get_main_tools")
    def test_agent_node_exhausts_retries_then_raises(
        self, mock_get_tools, mock_get_llm
    ):
        """Test agent node raises after exhausting retries."""
        from openai import BadRequestError

        from src.graph.nodes import agent_node

        mock_llm = MagicMock()
        mock_get_llm.return_value = mock_llm
        mock_get_tools.return_value = []

        # All 3 attempts fail
        mock_llm.bind_tools.return_value.invoke.side_effect = [
            BadRequestError(
                "tool call validation failed: missing properties: 'todo_id'",
                response=MagicMock(status_code=400),
                body={},
            ),
            BadRequestError(
                "tool call validation failed: missing properties: 'todo_id'",
                response=MagicMock(status_code=400),
                body={},
            ),
            BadRequestError(
                "tool call validation failed: missing properties: 'todo_id'",
                response=MagicMock(status_code=400),
                body={},
            ),
        ]

        state = {"messages": [HumanMessage(content="Test task")], "iteration_count": 0}

        try:
            agent_node(state)
            assert False, "Expected BadRequestError to be raised"
        except BadRequestError as e:
            assert "tool call validation failed" in str(e)

        # Should have tried 3 times
        assert mock_llm.bind_tools.return_value.invoke.call_count == 3

    @patch("src.graph.nodes.get_main_llm")
    @patch("src.graph.nodes.get_main_tools")
    def test_agent_node_no_retry_on_other_errors(self, mock_get_tools, mock_get_llm):
        """Test agent node doesn't retry on non-validation errors."""
        from unittest.mock import MagicMock

        from openai import APIError

        from src.graph.nodes import agent_node

        mock_llm = MagicMock()
        mock_get_llm.return_value = mock_llm
        mock_get_tools.return_value = []

        # Non-validation error - should not retry
        mock_request = MagicMock()
        mock_request.headers = {}
        mock_llm.bind_tools.return_value.invoke.side_effect = APIError(
            "Rate limited", request=mock_request, body=None
        )

        state = {"messages": [HumanMessage(content="Test task")], "iteration_count": 0}

        try:
            agent_node(state)
            assert False, "Expected APIError to be raised"
        except APIError:
            pass

        # Should have tried only once
        assert mock_llm.bind_tools.return_value.invoke.call_count == 1


class TestInvokeWithToolRetry:
    """Tests for the invoke_with_tool_retry helper function."""

    @patch("src.graph.nodes.get_main_llm")
    @patch("src.graph.nodes.get_main_tools")
    def test_invoke_with_tool_retry_uses_human_message_for_correction(
        self, mock_get_tools, mock_get_llm
    ):
        """Test that retry correction uses HumanMessage (not SystemMessage)."""
        from langchain_core.messages import HumanMessage
        from openai import BadRequestError

        from src.graph.nodes import invoke_with_tool_retry

        mock_llm = MagicMock()
        mock_get_llm.return_value = mock_llm
        mock_get_tools.return_value = []

        mock_response_success = MagicMock()
        mock_response_success.tool_calls = []
        mock_response_success.content = "Done"

        # First call fails with validation error, second succeeds
        mock_llm.bind_tools.return_value.invoke.side_effect = [
            BadRequestError(
                "tool call validation failed: missing properties: 'status'",
                response=MagicMock(status_code=400),
                body={},
            ),
            mock_response_success,
        ]

        initial_messages = [HumanMessage(content="Test task")]
        result = invoke_with_tool_retry(
            mock_llm.bind_tools.return_value, initial_messages
        )

        # Should have retried twice and succeeded
        assert mock_llm.bind_tools.return_value.invoke.call_count == 2
        assert result == mock_response_success

        # Verify the second call received a HumanMessage with corrective feedback
        call_args_list = mock_llm.bind_tools.return_value.invoke.call_args_list
        second_call_messages = call_args_list[1][0][
            0
        ]  # Second call, first arg (messages)

        # The last message should be a HumanMessage with corrective feedback
        assert isinstance(second_call_messages[-1], HumanMessage)
        assert "tool call validation failed" in second_call_messages[-1].content
        assert "status" in second_call_messages[-1].content

    @patch("src.graph.nodes.get_main_llm")
    @patch("src.graph.nodes.get_main_tools")
    def test_invoke_with_tool_retry_catches_tool_use_failed(
        self, mock_get_tools, mock_get_llm
    ):
        """Test that retry catches 'tool_use_failed' error pattern too."""
        from openai import BadRequestError

        from src.graph.nodes import invoke_with_tool_retry

        mock_llm = MagicMock()
        mock_get_llm.return_value = mock_llm
        mock_get_tools.return_value = []

        mock_response_success = MagicMock()
        mock_response_success.tool_calls = []
        mock_response_success.content = "Done"

        # Error with 'tool_use_failed' pattern
        mock_llm.bind_tools.return_value.invoke.side_effect = [
            BadRequestError(
                "tool_use_failed: invalid parameters for tool update_todo_status",
                response=MagicMock(status_code=400),
                body={},
            ),
            mock_response_success,
        ]

        initial_messages = [HumanMessage(content="Test task")]
        result = invoke_with_tool_retry(
            mock_llm.bind_tools.return_value, initial_messages
        )

        # Should have retried and succeeded
        assert mock_llm.bind_tools.return_value.invoke.call_count == 2
        assert result == mock_response_success

    @patch("src.graph.nodes.get_main_llm")
    @patch("src.graph.nodes.get_main_tools")
    def test_invoke_with_tool_retry_max_retries_exhausted(
        self, mock_get_tools, mock_get_llm
    ):
        """Test that retry exhausts and raises after max_retries."""
        from openai import BadRequestError

        from src.graph.nodes import invoke_with_tool_retry

        mock_llm = MagicMock()
        mock_get_llm.return_value = mock_llm
        mock_get_tools.return_value = []

        # All 3 attempts fail
        mock_llm.bind_tools.return_value.invoke.side_effect = [
            BadRequestError(
                "tool call validation failed: missing properties: 'todo_id'",
                response=MagicMock(status_code=400),
                body={},
            ),
            BadRequestError(
                "tool call validation failed: missing properties: 'todo_id'",
                response=MagicMock(status_code=400),
                body={},
            ),
            BadRequestError(
                "tool call validation failed: missing properties: 'todo_id'",
                response=MagicMock(status_code=400),
                body={},
            ),
        ]

        initial_messages = [HumanMessage(content="Test task")]

        try:
            invoke_with_tool_retry(
                mock_llm.bind_tools.return_value, initial_messages, max_retries=3
            )
            assert False, "Expected BadRequestError to be raised"
        except BadRequestError as e:
            assert "tool call validation failed" in str(e)

        # Should have tried 3 times
        assert mock_llm.bind_tools.return_value.invoke.call_count == 3

    @patch("src.graph.nodes.get_main_llm")
    @patch("src.graph.nodes.get_main_tools")
    def test_invoke_with_tool_retry_no_retry_on_other_errors(
        self, mock_get_tools, mock_get_llm
    ):
        """Test that retry doesn't happen on non-validation errors."""
        from unittest.mock import MagicMock

        from openai import APIError

        from src.graph.nodes import invoke_with_tool_retry

        mock_llm = MagicMock()
        mock_get_llm.return_value = mock_llm
        mock_get_tools.return_value = []

        # Non-validation error - should not retry
        mock_request = MagicMock()
        mock_request.headers = {}
        mock_llm.bind_tools.return_value.invoke.side_effect = APIError(
            "Rate limited", request=mock_request, body=None
        )

        initial_messages = [HumanMessage(content="Test task")]

        try:
            invoke_with_tool_retry(
                mock_llm.bind_tools.return_value, initial_messages, max_retries=3
            )
            assert False, "Expected APIError to be raised"
        except APIError:
            pass

        # Should have tried only once
        assert mock_llm.bind_tools.return_value.invoke.call_count == 1


class TestProcessToolsNodeStateMutation:
    """process_tools_node must genuinely mutate virtual filesystem and TODO state."""

    def test_process_tools_node_writes_file_and_todos(self):
        """write_file persists to state.files; write_todos/update_todo_status mutate state.todos."""
        from langchain_core.messages import AIMessage, ToolMessage

        from src.graph.nodes import process_tools_node

        # write_file then write_todos then update_todo_status across turns
        state = {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {"filename": "note.md", "content": "hello"},
                            "id": "call_1",
                        },
                        {
                            "name": "write_todos",
                            "args": {"todos": ["Task one", "Task two"]},
                            "id": "call_2",
                        },
                    ],
                )
            ],
            "files": {},
            "todos": [],
        }
        result = process_tools_node(state)

        assert "note.md" in result["files"]
        assert result["files"]["note.md"] == "hello"
        assert len(result["todos"]) == 2
        assert result["todos"][0]["task"] == "Task one"
        assert result["todos"][0]["status"] == "pending"
        assert result["todos"][1]["task"] == "Task two"
        # ToolMessages emitted for each call
        assert any(isinstance(m, ToolMessage) for m in result["messages"])

    def test_process_tools_node_updates_todo_status(self):
        """update_todo_status flips a todo's status in state.todos."""
        from langchain_core.messages import AIMessage

        from src.graph.nodes import process_tools_node

        state = {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "update_todo_status",
                            "args": {
                                "todo_id": 1,
                                "status": "completed",
                                "result": "done",
                            },
                            "id": "call_1",
                        }
                    ],
                )
            ],
            "files": {},
            "todos": [
                {
                    "id": 1,
                    "task": "Task one",
                    "status": "pending",
                    "result": None,
                    "assigned_to": None,
                }
            ],
        }
        result = process_tools_node(state)

        assert result["todos"][0]["status"] == "completed"
        assert result["todos"][0]["result"] == "done"

    def test_process_tools_node_delegation_invokes_sub_agent(self, monkeypatch):
        """task() delegation routes through handle_delegation and returns the sub-agent result."""
        from langchain_core.messages import AIMessage

        from src.graph.nodes import process_tools_node

        captured = {}

        def fake_handle_delegation(state, tool_call):
            captured["state"] = state
            captured["tool_call"] = tool_call
            return {
                "messages": [
                    {
                        "role": "tool",
                        "content": "Sub-agent 'research' result: findings",
                        "tool_call_id": tool_call["id"],
                    }
                ]
            }

        monkeypatch.setattr("src.graph.nodes.handle_delegation", fake_handle_delegation)

        state = {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "task",
                            "args": {
                                "agent_name": "research",
                                "task_description": "Research X",
                            },
                            "id": "call_delegate",
                        }
                    ],
                )
            ],
            "files": {},
            "todos": [],
        }
        result = process_tools_node(state)

        assert captured["tool_call"]["name"] == "task"
        assert any("findings" in m.content for m in result["messages"])
