"""
Search tools
"""
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.tools import tool
from typing import List, Dict
import os


def create_search_tool():
    """Create and configure the Tavily search tool"""
    tavily_api_key = os.getenv("TAVILY_API_KEY")
    
    if not tavily_api_key:
        raise ValueError("TAVILY_API_KEY not found in environment variables")
    
    return TavilySearchResults(
        max_results=5,
        search_depth="advanced",
        include_answer=True,
        include_raw_content=False
    )


@tool
def tavily_search(query: str) -> str:
    """
    Search the web for information using Tavily.
    
    Args:
        query: The search query
        
    Returns:
        Search results as formatted string
    """
    search_tool = create_search_tool()
    results = search_tool.invoke({"query": query})
    
    # Format results
    formatted_results = f"Search results for: {query}\n\n"
    
    for i, result in enumerate(results, 1):
        formatted_results += f"{i}. {result.get('title', 'No title')}\n"
        formatted_results += f"   {result.get('content', 'No content')}\n"
        formatted_results += f"   URL: {result.get('url', 'No URL')}\n\n"
    
    return formatted_results