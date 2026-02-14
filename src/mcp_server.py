import asyncio
import os
import sys
from typing import Any
from dotenv import load_dotenv

load_dotenv()
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp import types

from src.ingestion.document_loader import DocumentLoader
from src.retrieval.vector_store import VectorStore
from src.agents.rag_agent import RAGAgent

# Initialize
app = Server("agentic-rag")
vector_store = None
agent = None


def get_agent():
    global vector_store, agent
    if agent is None:
        vector_store = VectorStore(db_path="/Users/varaungandhi/Desktop/Vegam/milvus_data")
        agent = RAGAgent(vector_store, llm_provider="claude")
    return agent


@app.list_tools()
async def list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="query_documents",
            description="Query the RAG system to answer questions from indexed documents using agentic retrieval",
            inputSchema={
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "The question to answer from the documents"
                    }
                },
                "required": ["question"]
            }
        ),
        types.Tool(
            name="ingest_document",
            description="Ingest a document file into the RAG system vector store",
            inputSchema={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path to the document file to ingest"
                    }
                },
                "required": ["file_path"]
            }
        ),
        types.Tool(
            name="search_documents",
            description="Search for relevant document chunks using hybrid search",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query"
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of results to return",
                        "default": 5
                    }
                },
                "required": ["query"]
            }
        ),
        types.Tool(
            name="get_system_stats",
            description="Get statistics about the RAG system",
            inputSchema={
                "type": "object",
                "properties": {}
            }
        )
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict[str, Any]) -> list[types.TextContent]:
    try:
        if name == "query_documents":
            rag_agent = get_agent()
            result = rag_agent.query(arguments["question"])
            response = f"**Answer:** {result['answer']}\n\n"
            if result.get("sources"):
                response += f"**Sources:** {', '.join(result['sources'])}\n\n"
            if result.get("reasoning"):
                response += f"**Reasoning:** {result['reasoning']}"
            return [types.TextContent(type="text", text=response)]

        elif name == "ingest_document":
            file_path = arguments["file_path"]
            loader = DocumentLoader()
            rag_agent = get_agent()
            chunks = loader.load_file(file_path)
            rag_agent.vector_store.add_documents(chunks)
            return [types.TextContent(
                type="text",
                text=f"✅ Ingested {file_path}: {len(chunks)} chunks added to vector store"
            )]

        elif name == "search_documents":
            rag_agent = get_agent()
            top_k = arguments.get("top_k", 5)
            results = rag_agent.vector_store.hybrid_search(arguments["query"], top_k=top_k)
            response = f"Found {len(results)} relevant chunks:\n\n"
            for i, doc in enumerate(results, 1):
                response += f"**{i}. [{doc.metadata.get('source', 'unknown')}]**\n"
                response += f"{doc.page_content[:200]}...\n\n"
            return [types.TextContent(type="text", text=response)]

        elif name == "get_system_stats":
            rag_agent = get_agent()
            stats = rag_agent.vector_store.get_collection_stats()
            response = f"**RAG System Stats:**\n"
            response += f"- Total chunks indexed: {stats['total_entities']}\n"
            response += f"- Collection: {stats['collection_name']}\n"
            response += f"- Vector DB: Milvus Lite\n"
            response += f"- Embedding model: all-MiniLM-L6-v2\n"
            response += f"- LLM: Claude 3.5 Haiku\n"
            return [types.TextContent(type="text", text=response)]

        else:
            return [types.TextContent(type="text", text=f"Unknown tool: {name}")]

    except Exception as e:
        return [types.TextContent(type="text", text=f"❌ Error: {str(e)}")]


async def main():
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())


if __name__ == "__main__":
    print("🚀 Starting Agentic RAG MCP Server...")
    asyncio.run(main())