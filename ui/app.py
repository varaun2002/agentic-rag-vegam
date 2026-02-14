import streamlit as st
import os
import sys
import tempfile
from pathlib import Path
from dotenv import load_dotenv

import logging
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)

load_dotenv()
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ingestion.document_loader import DocumentLoader
from src.retrieval.vector_store import VectorStore
from src.agents.rag_agent import RAGAgent

st.set_page_config(
    page_title="Agentic RAG System",
    page_icon="🤖",
    layout="wide"
)

# Initialize session state
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "agent" not in st.session_state:
    st.session_state.agent = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []

@st.cache_resource
def init_vector_store():
    return VectorStore()

def init_agent(vs):
    return RAGAgent(vs, llm_provider=llm_provider)

# Header
st.title("🤖 Agentic RAG System")
st.markdown("*Powered by LangGraph + Milvus + Claude*")
st.divider()

# Sidebar
with st.sidebar:
    st.header("📁 Document Management")

    uploaded_files = st.file_uploader(
        "Upload Documents",
        type=["pdf", "docx", "pptx", "xlsx", "txt"],
        accept_multiple_files=True,
        help="Supports PDF, DOCX, PPTX, XLSX, TXT"
    )

    llm_provider = st.selectbox(
        "🤖 LLM Provider",
        ["claude", "ollama"],
        help="Claude: API-based | Ollama: Local/Private"
    )

    if uploaded_files and st.button("🚀 Process Documents", type="primary"):
        with st.spinner("Processing documents..."):
            try:
                if st.session_state.vector_store is None:
                    st.session_state.vector_store = init_vector_store()
                    st.session_state.agent = init_agent(st.session_state.vector_store)

                loader = DocumentLoader()
                all_chunks = []

                for file in uploaded_files:
                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=Path(file.name).suffix
                    ) as tmp:
                        tmp.write(file.getvalue())
                        tmp_path = tmp.name

                    chunks = loader.load_file(tmp_path)
                    # Fix metadata source name
                    for chunk in chunks:
                        chunk.metadata["source"] = file.name
                    all_chunks.extend(chunks)
                    os.unlink(tmp_path)

                st.session_state.vector_store.add_documents(all_chunks)
                st.session_state.uploaded_files.extend([f.name for f in uploaded_files])
                st.success(f"✅ Processed {len(uploaded_files)} files → {len(all_chunks)} chunks")

            except Exception as e:
                st.error(f"❌ Error: {str(e)}")

    # Show uploaded files
    if st.session_state.uploaded_files:
        st.subheader("📄 Indexed Documents")
        for fname in set(st.session_state.uploaded_files):
            st.markdown(f"- {fname}")

    st.divider()

    # Stats
    if st.session_state.vector_store:
        stats = st.session_state.vector_store.get_collection_stats()
        st.metric("Total Chunks", stats["total_entities"])

    st.divider()
    if st.button("🗑️ Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()

# Main chat area
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("💬 Chat")

    # Display chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg.get("sources"):
                with st.expander("📚 Sources"):
                    for src in msg["sources"]:
                        st.markdown(f"- `{src}`")
            if msg.get("reasoning"):
                with st.expander("🧠 Agent Reasoning"):
                    st.markdown(msg["reasoning"])

    # Query input
    query = st.chat_input("Ask a question about your documents...")

    if query:
        if st.session_state.agent is None:
            st.warning("⚠️ Please upload and process documents first!")
        else:
            # Show user message
            with st.chat_message("user"):
                st.write(query)
            st.session_state.chat_history.append({"role": "user", "content": query})

            # Get answer
            with st.chat_message("assistant"):
                with st.spinner("🤔 Thinking..."):
                    try:
                        result = st.session_state.agent.query(query)
                        st.write(result["answer"])

                        if result.get("sources"):
                            with st.expander("📚 Sources"):
                                for src in result["sources"]:
                                    st.markdown(f"- `{src}`")

                        if result.get("reasoning"):
                            with st.expander("🧠 Agent Reasoning"):
                                st.markdown(result["reasoning"])

                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": result["answer"],
                            "sources": result.get("sources", []),
                            "reasoning": result.get("reasoning", ""),
                        })
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")

with col2:
    st.subheader("🔄 Agent Workflow")
    st.markdown("""
```
    Query Input
        ↓
    🧭 Router Agent
    (needs retrieval?)
        ↓         ↓
    📚 Retriever  💬 Direct
    (Hybrid Search)   Answer
    Dense + BM25
        ↓
    ✍️ Generator
    (Claude LLM)
        ↓
    ✅ Validator
    (sufficient?)
        ↓
    Final Answer
```
    """)

    st.subheader("⚙️ System Info")
    st.markdown(f"""
    - **LLM:** {"Llama 3.2 (Local)" if llm_provider == "ollama" else "Claude 3.5 Haiku"}
    - **Vector DB:** Milvus Lite
    - **Embeddings:** all-MiniLM-L6-v2
    - **Retrieval:** Hybrid (Dense + BM25)
    - **Orchestration:** LangGraph
    - **Mode:** {"🔒 Private/Local" if llm_provider == "ollama" else "☁️ Cloud API"}
    """)