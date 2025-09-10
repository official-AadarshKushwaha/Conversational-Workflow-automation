# Conversational-Workflow-automation

# 🧠 Conversational Workflow Automation with LangGraph + Gemini 2.5 Pro

This project demonstrates a **conversational workflow automation system** built using  
[LangGraph](https://github.com/langchain-ai/langgraph), [LangChain](https://github.com/langchain-ai/langchain),  
[Google Gemini 2.5 Pro](https://ai.google/discover/gemini/), and [Tavily Search](https://tavily.com/).  

It enables **query routing, contextual search integration, and automated response generation** with  
**checkpointing (Memory / SQLite)** for reliable multi-session conversations.

---

## 🚀 Features
- **LangGraph-powered workflow** for modular query handling.
- **Router node** to decide whether search is required.
- **Tavily Search integration** for real-time contextual insights.
- **Gemini 2.5 Pro** as the LLM for natural language generation.
- **Checkpointing (Memory/SQLite)** to resume or switch sessions without losing context.
- **Interactive CLI mode** with commands to query, list checkpoints, and resume sessions.

---

## 📂 Project Structure
```
.
├── main.py              # Entry point for running the interactive terminal app
├── model.py             # Gemini 2.5 Pro model initialization with LangSmith tracing
├── nodes.py             # Router, search, and generate nodes for LangGraph
├── .env                 # API keys and configuration
├── requirements.txt     # Dependencies
└── README.md            # Project documentation
```

---

## ⚙️ Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/official-AadarshKushwaha/conversational-workflow-automation.git
   cd conversational-workflow-automation
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate   # On macOS/Linux
   venv\Scripts\activate      # On Windows
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables** in `.env` file:
   ```env
   GOOGLE_API_KEY=your_google_api_key
   TAVILY_API_KEY=your_tavily_api_key
   LANGCHAIN_API_KEY=your_langsmith_api_key
   LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
   LANGCHAIN_PROJECT=langgraph-gemini-project
   CHECKPOINT_TYPE=sqlite  # or memory
   ```

---

## ▶️ Usage

Run the interactive terminal app:
```bash
python main.py
```

### Commands inside the CLI:
- Type any query to get AI-powered insights.  
- `resume <thread_id>` → Resume from a saved checkpoint.  
- `list <thread_id>` → View checkpoints for a thread.  
- `switch <thread_id>` → Switch to another session.  
- `quit` or `exit` → Exit the app.  

---

## 🖥️ Demo (Sample Terminal Session)

```bash
$ python main.py
Starting a new thread: thread-abc123

>> What are the latest AI trends in healthcare?
[Router] → Search required
[Tavily] → Found 3 relevant sources
[Gemini] → "AI is being used in healthcare for drug discovery, medical imaging, and personalized treatment plans..."

>> list thread-abc123
Available checkpoints:
- ckp_001: After first query
- ckp_002: After second query

>> resume thread-abc123
Resuming from checkpoint: ckp_002
 
 

*(Optional: You can also add a screenshot image here if you capture your terminal and save it as `demo.png`)*

---

## 🛠️ Tech Stack
- **LangGraph** – State-based workflow orchestration  
- **LangChain** – LLM integration framework  
- **Gemini 2.5 Pro** – LLM for response generation  
- **Tavily Search** – Real-time search augmentation  
- **SQLite / Memory** – Checkpoint persistence  

---

## 📊 Example Workflow
1. User enters query  
2. Router node decides whether search is needed  
3. If needed → Tavily fetches results  
4. Gemini 2.5 Pro generates contextual response  
5. Conversation state is checkpointed for continuity  

---

## 📌 Future Enhancements
- Add **RAG pipeline** with vector database integration  
- Extend to **web-based UI (Streamlit/Gradio)**  
- Advanced **multi-turn dialogue analytics**  

---




