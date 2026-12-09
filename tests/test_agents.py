"""Tests for agents module."""
import os
from unittest.mock import MagicMock, patch

import pytest


class TestMainAgent:
    """Tests for main agent functions."""

    @patch.dict(os.environ, {"HUGGINGFACEHUB_API_TOKEN": "test-token"})
    @patch("src.agents.main_agent.HuggingFaceEndpoint")
    @patch("src.agents.main_agent.ChatHuggingFace")
    def test_get_main_llm_hf(self, mock_chat_hf, mock_hf_endpoint):
        """Test get_main_llm creates HF LLM correctly."""
        from src.agents.main_agent import get_main_llm
        
        mock_llm = MagicMock()
        mock_hf_endpoint.return_value = mock_llm
        mock_chat_instance = MagicMock()
        mock_chat_hf.return_value = mock_chat_instance
        
        result = get_main_llm()
        
        assert result == mock_chat_instance
        mock_hf_endpoint.assert_called_once()
        mock_chat_hf.assert_called_once_with(llm=mock_llm)

    @patch.dict(os.environ, {"LLM_PROVIDER": "groq", "LLM_API_KEY": "test-groq-key", "LLM_MODEL": "qwen/qwen3.8-27b"})
    @patch("src.agents.main_agent.ChatOpenAI")
    def test_get_main_llm_groq_provider(self, mock_chat_openai):
        """Test get_main_llm uses Groq provider when configured."""
        from src.agents.main_agent import get_main_llm
        
        mock_instance = MagicMock()
        mock_chat_openai.return_value = mock_instance
        
        result = get_main_llm()
        
        assert result == mock_instance
        mock_chat_openai.assert_called_once_with(
            model="qwen/qwen3.8-27b",
            base_url="https://api.groq.com/openai/v1",
            api_key="test-groq-key",
            temperature=0.1,
            max_tokens=4096,
        )

    @patch.dict(os.environ, {"LLM_PROVIDER": "gemini", "LLM_API_KEY": "test-gemini-key"}, clear=True)
    @patch("src.agents.main_agent.ChatGoogleGenerativeAI")
    def test_get_main_llm_gemini_provider_default_model(self, mock_chat_gemini):
        """Test get_main_llm uses native ChatGoogleGenerativeAI with default gemini-3.8-flash."""
        from src.agents.main_agent import get_main_llm

        mock_instance = MagicMock()
        mock_chat_gemini.return_value = mock_instance

        result = get_main_llm()

        assert result == mock_instance
        mock_chat_gemini.assert_called_once_with(
            model="gemini-3.8-flash",
            google_api_key="test-gemini-key",
        )

    @patch.dict(os.environ, {"LLM_PROVIDER": "gemini", "GEMINI_API_KEY": "test-gemini-env-key", "LLM_MODEL": "gemini-2.5-flash"}, clear=True)
    @patch("src.agents.main_agent.ChatGoogleGenerativeAI")
    def test_get_main_llm_gemini_provider_custom_model(self, mock_chat_gemini):
        """Test get_main_llm uses native ChatGoogleGenerativeAI with custom model and GEMINI_API_KEY."""
        from src.agents.main_agent import get_main_llm

        mock_instance = MagicMock()
        mock_chat_gemini.return_value = mock_instance

        result = get_main_llm()

        assert result == mock_instance
        mock_chat_gemini.assert_called_once_with(
            model="gemini-2.5-flash",
            google_api_key="test-gemini-env-key",
        )

    @patch.dict(os.environ, {"LLM_PROVIDER": "ollama", "LLM_MODEL": "qwen2.5:7b"})
    @patch("src.agents.main_agent.ChatOpenAI")
    def test_get_main_llm_ollama_provider(self, mock_chat_openai):
        """Test get_main_llm uses Ollama provider when configured."""
        from src.agents.main_agent import get_main_llm
        
        mock_instance = MagicMock()
        mock_chat_openai.return_value = mock_instance
        
        result = get_main_llm()
        
        assert result == mock_instance
        mock_chat_openai.assert_called_once_with(
            model="qwen2.5:7b",
            base_url="http://localhost:11434/v1",
            api_key="ollama-local",
            temperature=0.1,
            max_tokens=4096,
        )

    @patch.dict(os.environ, {"LLM_BASE_URL": "https://custom.example.com/v1", "LLM_API_KEY": "custom-key", "LLM_MODEL": "custom-model"})
    @patch("src.agents.main_agent.ChatOpenAI")
    def test_get_main_llm_custom_endpoint(self, mock_chat_openai):
        """Test get_main_llm uses custom OpenAI-compatible endpoint."""
        from src.agents.main_agent import get_main_llm
        
        mock_instance = MagicMock()
        mock_chat_openai.return_value = mock_instance
        
        result = get_main_llm()
        
        assert result == mock_instance
        mock_chat_openai.assert_called_once_with(
            model="custom-model",
            base_url="https://custom.example.com/v1",
            api_key="custom-key",
            temperature=0.1,
            max_tokens=4096,
        )

    @patch.dict(os.environ, {"OPENAI_BASE_URL": "https://legacy.example.com/v1", "OPENAI_API_KEY": "legacy-key", "MODEL_NAME": "legacy-model"})
    @patch("src.agents.main_agent.ChatOpenAI")
    def test_get_main_llm_legacy_openai_compat(self, mock_chat_openai):
        """Test get_main_llm falls back to legacy OPENAI_* vars."""
        from src.agents.main_agent import get_main_llm
        
        mock_instance = MagicMock()
        mock_chat_openai.return_value = mock_instance
        
        result = get_main_llm()
        
        assert result == mock_instance
        mock_chat_openai.assert_called_once_with(
            model="legacy-model",
            base_url="https://legacy.example.com/v1",
            api_key="legacy-key",
            temperature=0.1,
            max_tokens=4096,
        )

    @patch.dict(os.environ, {"LLM_PROVIDER": "groq", "LLM_API_KEY": "test-key", "HUGGINGFACEHUB_API_TOKEN": "hf-token"})
    @patch("src.agents.main_agent.ChatOpenAI")
    @patch("src.agents.main_agent.HuggingFaceEndpoint")
    def test_get_main_llm_priority_provider_over_hf(self, mock_hf_endpoint, mock_chat_openai):
        """Test LLM_PROVIDER takes priority over HF when both configured."""
        from src.agents.main_agent import get_main_llm
        
        mock_instance = MagicMock()
        mock_chat_openai.return_value = mock_instance
        
        result = get_main_llm()
        
        assert result == mock_instance
        mock_chat_openai.assert_called_once()
        mock_hf_endpoint.assert_not_called()

    @patch.dict(os.environ, {}, clear=True)
    def test_get_main_llm_no_provider_raises(self):
        """Test get_main_llm raises ValueError when no provider configured."""
        from src.agents.main_agent import get_main_llm
        
        with pytest.raises(ValueError, match="No LLM provider configured"):
            get_main_llm()

    @patch("src.tools.planning.write_todos")
    @patch("src.tools.planning.update_todo_status")
    @patch("src.tools.search.tavily_search")
    @patch("src.tools.filesystem.write_file")
    @patch("src.tools.filesystem.read_file")
    @patch("src.tools.filesystem.ls")
    @patch("src.tools.delegation.task")
    def test_get_main_tools(self, mock_task, mock_ls, mock_read_file, mock_write_file, mock_tavily_search, mock_update_todo_status, mock_write_todos):
        """Test get_main_tools returns all tools."""
        from src.agents.main_agent import get_main_tools
        
        # Configure mock names
        mock_write_todos.name = "write_todos"
        mock_update_todo_status.name = "update_todo_status"
        mock_tavily_search.name = "tavily_search"
        mock_write_file.name = "write_file"
        mock_read_file.name = "read_file"
        mock_ls.name = "ls"
        mock_task.name = "task"
        
        tools = get_main_tools()
        
        assert len(tools) == 7
        tool_names = [t.name for t in tools]
        assert "write_todos" in tool_names
        assert "update_todo_status" in tool_names
        assert "tavily_search" in tool_names
        assert "write_file" in tool_names
        assert "read_file" in tool_names
        assert "ls" in tool_names
        assert "task" in tool_names


class TestSubAgents:
    """Tests for sub-agents module."""

    @patch.dict(os.environ, {"HUGGINGFACEHUB_API_TOKEN": "test-token"})
    @patch("src.agents.main_agent.HuggingFaceEndpoint")
    @patch("src.agents.main_agent.ChatHuggingFace")
    def test_get_research_llm_hf(self, mock_chat_hf, mock_hf_endpoint):
        """Test get_research_llm creates HF LLM correctly."""
        from src.agents.sub_agents import get_research_llm
        
        mock_llm = MagicMock()
        mock_hf_endpoint.return_value = mock_llm
        mock_chat_instance = MagicMock()
        mock_chat_hf.return_value = mock_chat_instance
        
        result = get_research_llm()
        
        assert result == mock_chat_instance

    @patch.dict(os.environ, {"LLM_PROVIDER": "groq", "LLM_API_KEY": "test-groq-key", "LLM_MODEL": "qwen/qwen3.8-27b", "FAST_MODEL": "qwen/qwen3.8-27b"})
    @patch("src.agents.main_agent.ChatOpenAI")
    def test_get_research_llm_groq_provider(self, mock_chat_openai):
        """Test get_research_llm uses Groq provider when configured."""
        from src.agents.sub_agents import get_research_llm
        
        mock_instance = MagicMock()
        mock_chat_openai.return_value = mock_instance
        
        result = get_research_llm()
        
        assert result == mock_instance
        mock_chat_openai.assert_called_once_with(
            model="qwen/qwen3.8-27b",
            base_url="https://api.groq.com/openai/v1",
            api_key="test-groq-key",
            temperature=0.0,
            max_tokens=512,
        )

    @patch.dict(os.environ, {"LLM_PROVIDER": "gemini", "LLM_API_KEY": "test-gemini-key"}, clear=True)
    @patch("src.agents.main_agent.ChatGoogleGenerativeAI")
    def test_get_research_llm_gemini_provider_default_model(self, mock_chat_gemini):
        """Test get_research_llm uses native ChatGoogleGenerativeAI with default gemini-3.8-flash."""
        from src.agents.sub_agents import get_research_llm

        mock_instance = MagicMock()
        mock_chat_gemini.return_value = mock_instance

        result = get_research_llm()

        assert result == mock_instance
        mock_chat_gemini.assert_called_once_with(
            model="gemini-3.8-flash",
            google_api_key="test-gemini-key",
        )

    @patch.dict(os.environ, {"LLM_PROVIDER": "gemini", "LLM_API_KEY": "test-gemini-key", "LLM_MODEL": "gemini-2.5-flash"}, clear=True)
    @patch("src.agents.main_agent.ChatGoogleGenerativeAI")
    def test_get_research_llm_gemini_provider_custom_model(self, mock_chat_gemini):
        """Test get_research_llm uses native ChatGoogleGenerativeAI with custom model."""
        from src.agents.sub_agents import get_research_llm

        mock_instance = MagicMock()
        mock_chat_gemini.return_value = mock_instance

        result = get_research_llm()

        assert result == mock_instance
        mock_chat_gemini.assert_called_once_with(
            model="gemini-2.5-flash",
            google_api_key="test-gemini-key",
        )

    @patch.dict(os.environ, {"LLM_PROVIDER": "ollama", "LLM_MODEL": "qwen2.5:7b", "FAST_MODEL": "qwen2.5:7b"})
    @patch("src.agents.main_agent.ChatOpenAI")
    def test_get_research_llm_ollama_provider(self, mock_chat_openai):
        """Test get_research_llm uses Ollama provider when configured."""
        from src.agents.sub_agents import get_research_llm
        
        mock_instance = MagicMock()
        mock_chat_openai.return_value = mock_instance
        
        result = get_research_llm()
        
        assert result == mock_instance
        mock_chat_openai.assert_called_once_with(
            model="qwen2.5:7b",
            base_url="http://localhost:11434/v1",
            api_key="ollama-local",
            temperature=0.0,
            max_tokens=512,
        )

    @patch.dict(os.environ, {}, clear=True)
    def test_get_research_llm_no_provider_raises(self):
        """Test get_research_llm raises ValueError when no provider configured."""
        from src.agents.sub_agents import get_research_llm
        
        with pytest.raises(ValueError, match="No LLM provider configured"):
            get_research_llm()

    @patch.dict(os.environ, {"HUGGINGFACEHUB_API_TOKEN": "test-token"})
    @patch("src.agents.main_agent.HuggingFaceEndpoint")
    @patch("src.agents.main_agent.ChatHuggingFace")
    def test_get_code_llm_hf(self, mock_chat_hf, mock_hf_endpoint):
        """Test get_code_llm creates HF LLM correctly."""
        from src.agents.sub_agents import get_code_llm
        
        mock_llm = MagicMock()
        mock_hf_endpoint.return_value = mock_llm
        mock_chat_instance = MagicMock()
        mock_chat_hf.return_value = mock_chat_instance
        
        result = get_code_llm()
        
        assert result == mock_chat_instance

    @patch.dict(os.environ, {"LLM_PROVIDER": "groq", "LLM_API_KEY": "test-groq-key", "LLM_MODEL": "qwen/qwen3.8-27b", "REASON_MODEL": "qwen/qwen3.8-27b"})
    @patch("src.agents.main_agent.ChatOpenAI")
    def test_get_code_llm_groq_provider(self, mock_chat_openai):
        """Test get_code_llm uses Groq provider when configured."""
        from src.agents.sub_agents import get_code_llm
        
        mock_instance = MagicMock()
        mock_chat_openai.return_value = mock_instance
        
        result = get_code_llm()
        
        assert result == mock_instance
        mock_chat_openai.assert_called_once_with(
            model="qwen/qwen3.8-27b",
            base_url="https://api.groq.com/openai/v1",
            api_key="test-groq-key",
            temperature=0.1,
            max_tokens=8192,
        )

    @patch.dict(os.environ, {"LLM_PROVIDER": "gemini", "LLM_API_KEY": "test-gemini-key"}, clear=True)
    @patch("src.agents.main_agent.ChatGoogleGenerativeAI")
    def test_get_code_llm_gemini_provider_default_model(self, mock_chat_gemini):
        """Test get_code_llm uses native ChatGoogleGenerativeAI with default gemini-3.8-flash."""
        from src.agents.sub_agents import get_code_llm

        mock_instance = MagicMock()
        mock_chat_gemini.return_value = mock_instance

        result = get_code_llm()

        assert result == mock_instance
        mock_chat_gemini.assert_called_once_with(
            model="gemini-3.8-flash",
            google_api_key="test-gemini-key",
        )

    @patch.dict(os.environ, {"LLM_PROVIDER": "gemini", "LLM_API_KEY": "test-gemini-key", "LLM_MODEL": "gemini-2.5-flash"}, clear=True)
    @patch("src.agents.main_agent.ChatGoogleGenerativeAI")
    def test_get_code_llm_gemini_provider_custom_model(self, mock_chat_gemini):
        """Test get_code_llm uses native ChatGoogleGenerativeAI with custom model."""
        from src.agents.sub_agents import get_code_llm

        mock_instance = MagicMock()
        mock_chat_gemini.return_value = mock_instance

        result = get_code_llm()

        assert result == mock_instance
        mock_chat_gemini.assert_called_once_with(
            model="gemini-2.5-flash",
            google_api_key="test-gemini-key",
        )

    @patch.dict(os.environ, {"LLM_PROVIDER": "ollama", "LLM_MODEL": "qwen2.5:7b", "REASON_MODEL": "qwen2.5:7b"})
    @patch("src.agents.main_agent.ChatOpenAI")
    def test_get_code_llm_ollama_provider(self, mock_chat_openai):
        """Test get_code_llm uses Ollama provider when configured."""
        from src.agents.sub_agents import get_code_llm
        
        mock_instance = MagicMock()
        mock_chat_openai.return_value = mock_instance
        
        result = get_code_llm()
        
        assert result == mock_instance
        mock_chat_openai.assert_called_once_with(
            model="qwen2.5:7b",
            base_url="http://localhost:11434/v1",
            api_key="ollama-local",
            temperature=0.1,
            max_tokens=8192,
        )

    @patch.dict(os.environ, {}, clear=True)
    def test_get_code_llm_no_provider_raises(self):
        """Test get_code_llm raises ValueError when no provider configured."""
        from src.agents.sub_agents import get_code_llm
        
        with pytest.raises(ValueError, match="No LLM provider configured"):
            get_code_llm()

    @patch("src.agents.sub_agents.create_react_agent")
    @patch("src.agents.sub_agents.get_research_llm")
    def test_create_research_agent(self, mock_get_llm, mock_create_react):
        """Test create_research_agent creates agent with search tool."""
        from src.agents.sub_agents import create_research_agent
        
        mock_llm = MagicMock()
        mock_get_llm.return_value = mock_llm
        mock_agent = MagicMock()
        mock_create_react.return_value = mock_agent
        
        result = create_research_agent()
        
        assert result == mock_agent
        mock_create_react.assert_called_once()
        call_args = mock_create_react.call_args
        assert call_args[0][0] == mock_llm  # LLM is first arg
        # tools is passed as keyword argument
        tools = call_args.kwargs.get("tools", [])
        tool_names = [t.name for t in tools]
        assert "tavily_search" in tool_names
        # Check prompt kwarg
        assert call_args.kwargs.get("prompt") == "You are a specialized Research Agent. Use your search tools to gather up-to-date, deeply granular technical information on the requested topics and return comprehensive summaries."

    @patch("src.agents.sub_agents.create_react_agent")
    @patch("src.agents.sub_agents.get_code_llm")
    def test_create_code_agent(self, mock_get_llm, mock_create_react):
        """Test create_code_agent creates agent without tools."""
        from src.agents.sub_agents import create_code_agent
        
        mock_llm = MagicMock()
        mock_get_llm.return_value = mock_llm
        mock_agent = MagicMock()
        mock_create_react.return_value = mock_agent
        
        result = create_code_agent()
        
        assert result == mock_agent
        mock_create_react.assert_called_once()
        call_args = mock_create_react.call_args
        tools = call_args.kwargs.get("tools", [])
        assert tools == []  # No tools for code agent
        # Check prompt kwarg
        assert call_args.kwargs.get("prompt") == "You are a specialized Software Engineering Agent. Write clean, modular, production-ready, well-commented Python code matching the user's exact criteria."

    @patch("src.agents.sub_agents.create_react_agent")
    @patch("src.agents.sub_agents.get_research_llm")
    def test_get_sub_agent_research(self, mock_get_llm, mock_create_react):
        """Test getting research sub-agent returns compiled agent."""
        from src.agents.sub_agents import get_sub_agent
        
        mock_llm = MagicMock()
        mock_get_llm.return_value = mock_llm
        mock_agent = MagicMock()
        mock_create_react.return_value = mock_agent
        
        result = get_sub_agent("research")
        
        assert result == mock_agent
        mock_create_react.assert_called_once()

    @patch("src.agents.sub_agents.create_react_agent")
    @patch("src.agents.sub_agents.get_code_llm")
    def test_get_sub_agent_code(self, mock_get_llm, mock_create_react):
        """Test getting code sub-agent returns compiled agent."""
        from src.agents.sub_agents import get_sub_agent
        
        mock_llm = MagicMock()
        mock_get_llm.return_value = mock_llm
        mock_agent = MagicMock()
        mock_create_react.return_value = mock_agent
        
        result = get_sub_agent("code")
        
        assert result == mock_agent
        mock_create_react.assert_called_once()

    def test_get_sub_agent_unknown(self):
        """Test getting unknown sub-agent returns None."""
        from src.agents.sub_agents import get_sub_agent
        
        result = get_sub_agent("unknown")
        
        assert result is None