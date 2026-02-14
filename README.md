# 🤖 Agentic RAG System

> Built for Vegam Solutions AI Engineer Assignment

A production-grade Agentic RAG system powered by **LangGraph + Milvus + Claude/Ollama** with MCP server integration.

## Architecture
```
User Query
    ↓
Streamlit UI  ←→  Claude Desktop (via MCP)
    ↓
LangGraph Agent (Router → Retriever → Generator → Validator)
    ↓
Milvus Lite (Hybrid Search: Dense + BM25 + RRF)
    ↓
Claude 3.5 Haiku / Llama 3.2 (Ollama)
    ↓
Answer + Sources + Reasoning
```

## Features

- **Multi-format ingestion** - PDF, DOCX, PPTX, XLSX, TXT
- **Milvus vector store** - Production-grade with IVF_FLAT index
- **Hybrid retrieval** - Dense semantic + BM25 sparse + Reciprocal Rank Fusion
- **LangGraph agentic workflow** - Router, Retriever, Generator, Validator nodes
- **Dual LLM support** - Claude API (cloud) + Ollama/Llama3.2 (local/private)
- **MCP server** - Claude Desktop integration with 4 tools
- **Comprehensive error handling** - Retry logic, graceful degradation, input validation
- **Clean Streamlit UI** - Chat interface with sources and agent reasoning

## Tech Stack

| Component | Technology |
|-----------|------------|
| Vector DB | Milvus Lite |
| Embeddings | all-MiniLM-L6-v2 (384-dim) |
| Orchestration | LangGraph |
| LLM (cloud) | Claude 3.5 Haiku |
| LLM (local) | Llama 3.2 via Ollama |
| UI | Streamlit |
| MCP | Model Context Protocol |

## Quick Start
```bash
# 1. Clone and setup
git clone https://github.com/YOUR_USERNAME/agentic-rag-vegam.git
cd agentic-rag-vegam
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env
# Add your ANTHROPIC_API_KEY to .env

# 3. Run Streamlit UI
streamlit run ui/app.py

# 4. (Optional) Run with local LLM
ollama pull llama3.2
# Select "ollama" in UI dropdown
```

## MCP Server Setup (Claude Desktop)
```bash
# Add to ~/Library/Application Support/Claude/claude_desktop_config.json
{
  "mcpServers": {
    "agentic-rag": {
      "command": "/path/to/venv/bin/python",
      "args": ["/path/to/src/mcp_server.py"],
      "env": {
        "ANTHROPIC_API_KEY": "your_key",
        "PYTHONPATH": "/path/to/project"
      }
    }
  }
}
```

## MCP Tools

| Tool | Description |
|------|-------------|
| `query_documents` | Full agentic RAG query with validation |
| `ingest_document` | Ingest a file into vector store |
| `search_documents` | Direct hybrid search |
| `get_system_stats` | System health check |

## Agent Workflow
```
Query Input
    ↓
🧭 Router (needs retrieval?)
    ↓              ↓
📚 Retriever    💬 Direct Answer
(Dense + BM25)
    ↓
✍️ Generator (Claude/Ollama)
    ↓
✅ Validator (sufficient?)
    ↓              ↓
🔄 Retry        Final Answer
```

## Project Structure
```
├── src/
│   ├── agents/rag_agent.py      # LangGraph agentic workflow
│   ├── ingestion/document_loader.py  # Multi-format document parser
│   ├── retrieval/vector_store.py     # Milvus + hybrid search
│   ├── utils/error_handler.py        # Retry logic, custom exceptions
│   └── mcp_server.py                 # MCP server for Claude Desktop
├── ui/
│   └── app.py                   # Streamlit chat interface
├── data/                        # Sample documents
├── requirements.txt
└── .env.example
```

## Environment Variables
```bash
ANTHROPIC_API_KEY=sk-ant-...   # Required for Claude
MILVUS_HOST=localhost           # Optional, defaults to embedded
MILVUS_PORT=19530              # Optional
```
