"""
Node definitions for the LangGraph workflow
"""
import os
from typing import Dict, Any, List
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.schema import HumanMessage, AIMessage
from model import get_gemini_model
import logging

# Set up logging
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

# Initialize tools and model
search_tool = TavilySearchResults(
    api_key=os.getenv("TAVILY_API_KEY"),
    max_results=5,
    search_depth="advanced"
)
model = get_gemini_model()

class GraphState:
    """State management for the graph"""
    def __init__(self):
        self.messages: List = []
        self.search_results: List = []
        self.final_response: str = ""
        self.needs_search: bool = False
        self.search_query: str = ""
        self.iteration_count: int = 0

def router_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Router node to determine if search is needed
    """
    logger.info("Executing router node")
    
    # Get the last message
    last_message = state.get("messages", [])[-1] if state.get("messages") else ""
    user_query = last_message.content if hasattr(last_message, 'content') else str(last_message)
    
    # Simple logic to determine if search is needed
    search_keywords = [
        "current", "latest", "recent", "news", "today", "2024", "2025",
        "what's happening", "update", "real-time", "live"
    ]
    
    needs_search = any(keyword in user_query.lower() for keyword in search_keywords)
    
    state["needs_search"] = needs_search
    if needs_search:
        state["search_query"] = user_query
    
    logger.info(f"Router decision: needs_search = {needs_search}")
    return state

def search_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Search node using Tavily
    """
    logger.info("Executing search node")
    
    search_query = state.get("search_query", "")
    
    try:
        # Perform search
        search_results = search_tool.run(search_query)
        state["search_results"] = search_results
        logger.info(f"Search completed with {len(search_results)} results")
        
    except Exception as e:
        logger.error(f"Search failed: {e}")
        state["search_results"] = []
    
    return state

def generate_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generate response using Gemini model
    """
    logger.info("Executing generate node")
    
    messages = state.get("messages", [])
    search_results = state.get("search_results", [])
    
    # Prepare context
    context = ""
    if search_results:
        context = "\n\nSearch Results:\n"
        for i, result in enumerate(search_results[:3], 1):
            if isinstance(result, dict):
                title = result.get("title", "")
                content = result.get("content", "")
                url = result.get("url", "")
                context += f"{i}. {title}\n{content}\n{url}\n\n"
            else:
                context += f"{i}. {str(result)}\n\n"
    
    # Create prompt
    if messages:
        user_message = messages[-1]
        prompt = f"""Based on the user's question: {user_message.content if hasattr(user_message, 'content') else str(user_message)}
        
        {context}
        
        Please provide a comprehensive and helpful response. If search results are provided, incorporate the relevant information into your answer."""
    else:
        prompt = "Hello! How can I help you today?"
    
    try:
        # Generate response
        response = model.invoke([HumanMessage(content=prompt)])
        state["final_response"] = response.content
        
        # Add to message history
        if "messages" not in state:
            state["messages"] = []
        state["messages"].append(AIMessage(content=response.content))
        
        logger.info("Response generated successfully")
        
    except Exception as e:
        logger.error(f"Generation failed: {e}")
        state["final_response"] = f"I apologize, but I encountered an error: {str(e)}"
    
    return state

def should_search(state: Dict[str, Any]) -> str:
    """
    Conditional edge function to determine next step
    """
    needs_search = state.get("needs_search", False)
    return "search" if needs_search else "generate"

def continue_or_end(state: Dict[str, Any]) -> str:
    """
    Determine if the workflow should continue or end
    """
    # Simple logic - end after generating response
    return "end"