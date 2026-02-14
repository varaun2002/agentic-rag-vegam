from src.utils.error_handler import retry_with_backoff, logger, LLMError, RetrievalError
from typing import TypedDict, List, Annotated
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
import operator
import os


class AgentState(TypedDict):
    query: str
    retrieved_docs: List[Document]
    needs_retrieval: bool
    answer: str
    reasoning: str
    messages: Annotated[List, operator.add]
    iterations: int


class RAGAgent:
    def __init__(self, vector_store, llm_provider: str = "claude"):
        self.vector_store = vector_store
        self.llm = self._init_llm(llm_provider)
        self.graph = self._build_graph()

    def _init_llm(self, provider: str):
        if provider == "ollama":
            from langchain_ollama import ChatOllama
            print("🦙 Using Ollama (Local LLM - Llama3.2)")
            return ChatOllama(
                model="llama3.2",
                temperature=0.1,
            )
        elif provider == "claude":
            from langchain_anthropic import ChatAnthropic
            print("🤖 Using Claude (Anthropic)")
            return ChatAnthropic(
                model="claude-3-5-haiku-20241022",
                anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
                temperature=0.1,
            )
        else:
            raise ValueError(f"Unknown LLM provider: {provider}")

    def _build_graph(self):
        workflow = StateGraph(AgentState)
        workflow.add_node("router", self.router_node)
        workflow.add_node("retriever", self.retriever_node)
        workflow.add_node("generator", self.generator_node)
        workflow.add_node("validator", self.validator_node)
        workflow.set_entry_point("router")
        workflow.add_conditional_edges(
            "router",
            self.should_retrieve,
            {"retrieve": "retriever", "direct": "generator"}
        )
        workflow.add_edge("retriever", "generator")
        workflow.add_conditional_edges(
            "generator",
            self.should_validate,
            {"validate": "validator", "end": END}
        )
        workflow.add_conditional_edges(
            "validator",
            self.validation_decision,
            {"retry": "retriever", "accept": END}
        )
        return workflow.compile()

    def _call_llm_with_retry(self, prompt: str, max_retries: int = 3) -> str:
        """LLM call with automatic retry on failure."""
        last_exception = None
        for attempt in range(max_retries):
            try:
                response = self.llm.invoke([HumanMessage(content=prompt)])
                return response.content
            except Exception as e:
                last_exception = e
                import time
                wait_time = 2 ** attempt
                logger.warning(f"LLM call attempt {attempt + 1}/{max_retries} failed: {e}. Retrying in {wait_time}s...")
                time.sleep(wait_time)
        logger.error(f"All {max_retries} LLM attempts failed")
        raise LLMError(f"LLM failed after {max_retries} attempts: {last_exception}")

    def router_node(self, state: AgentState) -> AgentState:
        """Decides if query needs document retrieval or can be answered directly."""
        query = state["query"]
        prompt = f"""Analyze this query and decide if it needs document retrieval.

Query: {query}

Respond with ONLY 'RETRIEVE' if the query needs specific document information.
Respond with ONLY 'DIRECT' if it's a general question (greetings, simple facts, etc).

Decision:"""
        try:
            response = self._call_llm_with_retry(prompt)
            needs_retrieval = "RETRIEVE" in response.upper()
        except Exception as e:
            logger.error(f"Router failed: {e}, defaulting to retrieval")
            needs_retrieval = True

        return {
            **state,
            "needs_retrieval": needs_retrieval,
            "reasoning": f"Router decision: {'Retrieve docs' if needs_retrieval else 'Direct answer'}",
            "messages": [HumanMessage(content=query)],
            "iterations": 0,
        }

    def retriever_node(self, state: AgentState) -> AgentState:
        """Retrieves relevant documents using hybrid search."""
        query = state["query"]
        print(f"🔍 Retrieving documents for: {query}")
        try:
            docs = self.vector_store.hybrid_search(query, top_k=5)
            print(f"📄 Retrieved {len(docs)} documents")
        except Exception as e:
            logger.error(f"Retrieval failed: {e}")
            docs = []
        return {
            **state,
            "retrieved_docs": docs,
            "iterations": state.get("iterations", 0) + 1,
        }

    def generator_node(self, state: AgentState) -> AgentState:
        """Generates answer from retrieved context."""
        query = state["query"]
        docs = state.get("retrieved_docs", [])

        if docs:
            context = "\n\n".join([
                f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
                for doc in docs
            ])
            prompt = f"""You are a helpful AI assistant. Answer the question using ONLY the provided context.
If the context doesn't contain enough information, say so clearly.

Context:
{context}

Question: {query}

Provide a clear, accurate, and well-structured answer:"""
        else:
            prompt = f"""You are a helpful AI assistant. Answer this question directly:
Question: {query}"""

        try:
            answer = self._call_llm_with_retry(prompt)
        except Exception as e:
            logger.error(f"Generator failed: {e}")
            answer = "I encountered an error generating the answer. Please try again."

        return {
            **state,
            "answer": answer,
            "messages": [AIMessage(content=answer)],
        }

    def validator_node(self, state: AgentState) -> AgentState:
        """Validates if the answer is sufficient."""
        query = state["query"]
        answer = state["answer"]
        prompt = f"""Evaluate if this answer sufficiently addresses the question.

Question: {query}
Answer: {answer}

Respond with ONLY 'SUFFICIENT' or 'INSUFFICIENT':"""
        try:
            response = self._call_llm_with_retry(prompt)
            is_sufficient = "SUFFICIENT" in response.upper()
        except Exception as e:
            logger.error(f"Validator failed: {e}, accepting answer")
            is_sufficient = True

        return {
            **state,
            "reasoning": f"Validator: {'Answer accepted' if is_sufficient else 'Need better retrieval'}",
            "needs_retrieval": not is_sufficient,
        }

    def should_retrieve(self, state: AgentState) -> str:
        return "retrieve" if state["needs_retrieval"] else "direct"

    def should_validate(self, state: AgentState) -> str:
        return "validate" if state.get("retrieved_docs") else "end"

    def validation_decision(self, state: AgentState) -> str:
        if state["needs_retrieval"] and state.get("iterations", 0) < 2:
            return "retry"
        return "accept"

    def query(self, question: str) -> dict:
        if not question or not question.strip():
            return {"answer": "Please provide a valid question.", "sources": [], "reasoning": ""}
        if len(question) > 2000:
            return {"answer": "Question too long. Please keep under 2000 characters.", "sources": [], "reasoning": ""}

        initial_state = {
            "query": question,
            "retrieved_docs": [],
            "needs_retrieval": True,
            "answer": "",
            "reasoning": "",
            "messages": [],
            "iterations": 0,
        }
        try:
            result = self.graph.invoke(initial_state)
            return {
                "answer": result["answer"],
                "sources": list(set([
                    doc.metadata.get("source", "unknown")
                    for doc in result.get("retrieved_docs", [])
                ])),
                "reasoning": result.get("reasoning", ""),
            }
        except Exception as e:
            logger.error(f"Query failed: {e}")
            return {"answer": f"System error: {str(e)}", "sources": [], "reasoning": "Error occurred"}