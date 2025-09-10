"""
Model configuration for Gemini 2.5 Pro with LangSmith tracing
"""
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.callbacks import LangChainTracer
from langsmith import Client

def get_gemini_model():
    """Initialize Gemini 2.5 Pro model with LangSmith tracing"""
    
    # Initialize LangSmith client and tracer
    langsmith_client = Client(
        api_url=os.getenv("LANGCHAIN_ENDPOINT", "https://api.smith.langchain.com"),
        api_key=os.getenv("LANGCHAIN_API_KEY")
    )
    
    tracer = LangChainTracer(
        project_name=os.getenv("LANGCHAIN_PROJECT", "langgraph-gemini-project"),
        client=langsmith_client
    )
    
    # Initialize Gemini 2.5 Pro
    model = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash-exp",  # Use the latest available Gemini model
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0.1,
        max_tokens=8192,
        callbacks=[tracer]
    )
    
    return model

def get_model_config():
    """Get model configuration settings"""
    return {
        "model_name": "gemini-2.0-flash-exp",
        "temperature": 0.1,
        "max_tokens": 8192,
        "streaming": True
    }