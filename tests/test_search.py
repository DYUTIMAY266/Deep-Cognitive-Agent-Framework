"""Tests for search tools."""
import os
from unittest.mock import MagicMock, patch

import pytest

from src.tools.search import create_search_tool, tavily_search


class TestCreateSearchTool:
    """Tests for the create_search_tool function."""

    @patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"})
    @patch("src.tools.search.TavilySearch")
    def test_create_search_tool_with_key(self, mock_tavily):
        """Test creating search tool with API key."""
        mock_instance = MagicMock()
        mock_tavily.return_value = mock_instance
        
        tool = create_search_tool()
        
        assert tool == mock_instance
        mock_tavily.assert_called_once_with(
            max_results=5,
            search_depth="advanced",
            include_answer=True,
            include_raw_content=False,
            tavily_api_key="test-key"
        )

    @patch.dict(os.environ, {}, clear=True)
    def test_create_search_tool_without_key_raises(self):
        """Test that missing API key raises ValueError."""
        with pytest.raises(ValueError, match="TAVILY_API_KEY not found"):
            create_search_tool()


class TestTavilySearch:
    """Tests for the tavily_search tool."""

    @patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"})
    @patch("src.tools.search.create_search_tool")
    def test_tavily_search_formats_results(self, mock_create_tool):
        """Test that tavily_search formats results correctly."""
        mock_tool = MagicMock()
        mock_tool.invoke.return_value = [
            {
                "title": "AI News",
                "content": "Latest AI developments",
                "url": "https://example.com/ai-news"
            },
            {
                "title": "ML Research",
                "content": "New ML paper published",
                "url": "https://example.com/ml-research"
            }
        ]
        mock_create_tool.return_value = mock_tool

        result = tavily_search.invoke({"query": "AI developments 2024"})

        assert "Search results for: AI developments 2024" in result
        assert "1. AI News" in result
        assert "Latest AI developments" in result
        assert "https://example.com/ai-news" in result
        assert "2. ML Research" in result
        assert "New ML paper published" in result
        assert "https://example.com/ml-research" in result

    @patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"})
    @patch("src.tools.search.create_search_tool")
    def test_tavily_search_empty_results(self, mock_create_tool):
        """Test tavily_search with empty results."""
        mock_tool = MagicMock()
        mock_tool.invoke.return_value = []
        mock_create_tool.return_value = mock_tool

        result = tavily_search.invoke({"query": "nonexistent topic"})

        assert "Search results for: nonexistent topic" in result