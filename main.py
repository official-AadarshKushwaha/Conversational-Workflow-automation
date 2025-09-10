"""
Main file for compiling and executing the LangGraph workflow with checkpointing
"""
import os
from typing import Dict, Any, Optional
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain.schema import HumanMessage
import logging
import sqlite3
from pathlib import Path

# Load environment variables
load_dotenv()

# Import nodes
from nodes import (
    GraphState,
    router_node,
    search_node,
    generate_node,
    should_search,
    continue_or_end
)

# Set up logging
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)


def create_checkpointer(checkpoint_type: str = "memory") -> Any:
    """
    Create checkpointer based on type
    """
    if checkpoint_type == "memory":
        logger.info("Using in-memory checkpointer")
        return MemorySaver()
    
    elif checkpoint_type == "sqlite":
        # Create checkpoints directory if it doesn't exist
        checkpoint_dir = Path("checkpoints")
        checkpoint_dir.mkdir(exist_ok=True)
        
        db_path = checkpoint_dir / "checkpoints.db"
        logger.info(f"Using SQLite checkpointer at {db_path}")
        
        # Initialize SQLite connection
        conn = sqlite3.connect(str(db_path), check_same_thread=False)
        return SqliteSaver(conn)
    
    else:
        logger.warning(f"Unknown checkpoint type: {checkpoint_type}, defaulting to memory")
        return MemorySaver()


def create_graph(checkpoint_type: str = "memory"):
    """
    Create and compile the LangGraph workflow with checkpointing
    """
    logger.info("Creating LangGraph workflow with checkpointing")
    
    # Create checkpointer
    checkpointer = create_checkpointer(checkpoint_type)
    
    # Create a new graph
    workflow = StateGraph(dict)
    
    # Add nodes
    workflow.add_node("router", router_node)
    workflow.add_node("search", search_node)
    workflow.add_node("generate", generate_node)
    
    # Add edges
    workflow.set_entry_point("router")
    
    # Conditional edge from router
    workflow.add_conditional_edges(
        "router",
        should_search,
        {
            "search": "search",
            "generate": "generate"
        }
    )
    
    # Edge from search to generate
    workflow.add_edge("search", "generate")
    
    # Conditional edge from generate to end
    workflow.add_conditional_edges(
        "generate",
        continue_or_end,
        {
            "end": END
        }
    )
    
    # Compile the graph with checkpointer
    app = workflow.compile(checkpointer=checkpointer)
    logger.info("Graph compiled successfully with checkpointing enabled")
    
    return app


def run_query(app, query: str, thread_id: str = "default_thread") -> Dict[str, Any]:
    """
    Run a single query through the graph with checkpointing
    """
    logger.info(f"Processing query: {query} (Thread: {thread_id})")
    
    # Initialize state
    initial_state = {
        "messages": [HumanMessage(content=query)],
        "search_results": [],
        "final_response": "",
        "needs_search": False,
        "search_query": "",
        "iteration_count": 0
    }
    
    # Configuration for checkpointing
    config = {
        "configurable": {
            "thread_id": thread_id,
            "checkpoint_ns": "main_workflow"
        }
    }
    
    try:
        # Run the graph with checkpointing
        final_state = app.invoke(initial_state, config=config)
        logger.info(f"Query processed successfully with checkpoint saved for thread {thread_id}")
        
        # Add checkpoint information to response
        final_state["checkpoint_thread_id"] = thread_id
        final_state["checkpoint_saved"] = True
        
        return final_state
        
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        return {
            "final_response": f"An error occurred: {str(e)}",
            "error": str(e),
            "checkpoint_thread_id": thread_id,
            "checkpoint_saved": False
        }


def resume_from_checkpoint(app, thread_id: str) -> Optional[Dict[str, Any]]:
    """
    Resume execution from a specific checkpoint
    """
    logger.info(f"Attempting to resume from checkpoint for thread: {thread_id}")
    
    config = {
        "configurable": {
            "thread_id": thread_id,
            "checkpoint_ns": "main_workflow"
        }
    }
    
    try:
        # Get the current state from checkpoint
        state = app.get_state(config)
        
        if state and state.values:
            logger.info(f"Successfully retrieved checkpoint for thread {thread_id}")
            return state.values
        else:
            logger.warning(f"No checkpoint found for thread {thread_id}")
            return None
            
    except Exception as e:
        logger.error(f"Error resuming from checkpoint: {e}")
        return None


def list_checkpoints(app, thread_id: str) -> list:
    """
    List all checkpoints for a specific thread
    """
    logger.info(f"Listing checkpoints for thread: {thread_id}")
    
    config = {
        "configurable": {
            "thread_id": thread_id,
            "checkpoint_ns": "main_workflow"
        }
    }
    
    try:
        # Get checkpoint history
        checkpoints = list(app.get_state_history(config))
        logger.info(f"Found {len(checkpoints)} checkpoints for thread {thread_id}")
        return checkpoints
        
    except Exception as e:
        logger.error(f"Error listing checkpoints: {e}")
        return []


def interactive_mode(app):
    """
    Run the application in interactive mode with checkpoint management
    """
    print("🚀 LangGraph + Gemini 2.5 Pro + Tavily Search (with Checkpointing)")
    print("=" * 60)
    print("Commands:")
    print("  - Type your query normally")
    print("  - 'resume <thread_id>' - Resume from checkpoint")
    print("  - 'list <thread_id>' - List checkpoints for thread")
    print("  - 'switch <thread_id>' - Switch to different thread")
    print("  - 'quit' or 'exit' - Stop the application")
    print()
    
    current_thread = "main_session"
    print(f"Current thread: {current_thread}")
    print()
    
    while True:
        try:
            user_input = input("You: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
                
            if not user_input:
                continue
            
            # Handle special commands
            if user_input.startswith('resume '):
                thread_id = user_input.split(' ', 1)[1]
                state = resume_from_checkpoint(app, thread_id)
                if state:
                    print(f"✅ Resumed from checkpoint for thread: {thread_id}")
                    print(f"Last response: {state.get('final_response', 'No response found')}")
                    current_thread = thread_id
                else:
                    print(f"❌ No checkpoint found for thread: {thread_id}")
                continue
                
            elif user_input.startswith('list '):
                thread_id = user_input.split(' ', 1)[1]
                checkpoints = list_checkpoints(app, thread_id)
                print(f"📋 Found {len(checkpoints)} checkpoints for thread: {thread_id}")
                for i, checkpoint in enumerate(checkpoints[:5]):  # Show last 5
                    print(f"  {i+1}. Checkpoint ID: {checkpoint.config.get('configurable', {}).get('checkpoint_id', 'N/A')}")
                continue
                
            elif user_input.startswith('switch '):
                current_thread = user_input.split(' ', 1)[1]
                print(f"🔄 Switched to thread: {current_thread}")
                continue
            
            # Process normal query
            print(f"\n🤔 Processing... (Thread: {current_thread})")
            result = run_query(app, user_input, current_thread)
            
            # Show checkpoint status
            if result.get('checkpoint_saved'):
                print(f"💾 Checkpoint saved for thread: {current_thread}")
            
            print(f"\n🤖 Assistant: {result.get('final_response', 'No response generated')}")
            
            # Show search results if any
            search_results = result.get('search_results', [])
            if search_results:
                print(f"\n📊 Found {len(search_results)} search results")
            
            print("\n" + "="*60 + "\n")
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}\n")


def main():
    """
    Main function with checkpoint configuration
    """
    # Check required environment variables
    required_vars = ["GOOGLE_API_KEY", "TAVILY_API_KEY", "LANGCHAIN_API_KEY"]
    missing_vars = [var for var in required_vars if not os.getenv(var)]
    
    if missing_vars:
        logger.error(f"Missing required environment variables: {', '.join(missing_vars)}")
        print(f"❌ Missing environment variables: {', '.join(missing_vars)}")
        print("Please check your .env file")
        return
    
    # Get checkpoint type from environment or default to memory
    checkpoint_type = os.getenv("CHECKPOINT_TYPE", "memory").lower()
    
    # Create and compile graph with checkpointing
    try:
        app = create_graph(checkpoint_type)
        print("✅ Graph compiled successfully with checkpointing enabled")
        print(f"📁 Using {checkpoint_type} checkpointer")
        
        # Run in interactive mode
        interactive_mode(app)
        
    except Exception as e:
        logger.error(f"Failed to create graph: {e}")
        print(f"❌ Failed to create graph: {e}")


if __name__ == "__main__":
    main()
