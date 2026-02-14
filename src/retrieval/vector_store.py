import os
import numpy as np
from typing import List, Tuple
from langchain_core.documents import Document
from pymilvus import (
    connections, Collection, CollectionSchema,
    FieldSchema, DataType, utility
)
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi


class VectorStore:
    def __init__(self, collection_name: str = "rag_documents", db_path: str = "./milvus_data"):
        self.collection_name = collection_name
        self.db_path = db_path
        self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        self.dimension = 384
        self.collection = None
        self.documents = []  # Keep for BM25
        self._connect()
        self._create_collection()

    def _connect(self):
        from milvus import default_server
        default_server.set_base_dir(self.db_path)
        default_server.start()
        connections.connect(host="127.0.0.1", port=default_server.listen_port)
        print("✅ Connected to Milvus")

    def _create_collection(self):
        if utility.has_collection(self.collection_name):
            self.collection = Collection(self.collection_name)
            self.collection.load()
            print(f"✅ Loaded existing collection: {self.collection_name}")
            return

        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=65535),
            FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=512),
            FieldSchema(name="file_type", dtype=DataType.VARCHAR, max_length=50),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.dimension),
        ]
        schema = CollectionSchema(fields=fields, description="RAG Document Store")
        self.collection = Collection(name=self.collection_name, schema=schema)

        index_params = {
            "metric_type": "COSINE",
            "index_type": "IVF_FLAT",
            "params": {"nlist": 128},
        }
        self.collection.create_index(field_name="embedding", index_params=index_params)
        self.collection.load()
        print(f"✅ Created new collection: {self.collection_name}")

    def add_documents(self, documents: List[Document]):
        if not documents:
            return
        contents = [doc.page_content for doc in documents]
        sources = [doc.metadata.get("source", "unknown") for doc in documents]
        file_types = [doc.metadata.get("file_type", "unknown") for doc in documents]
        print(f"🔄 Generating embeddings for {len(documents)} chunks...")
        embeddings = self.embedding_model.encode(contents, show_progress_bar=True)
        data = [contents, sources, file_types, embeddings.tolist()]
        self.collection.insert(data)
        import time
        time.sleep(1)
        self.documents.extend(documents)
        print(f"✅ Inserted {len(documents)} chunks into Milvus")

    def dense_search(self, query: str, top_k: int = 5) -> List[Tuple[Document, float]]:
        query_embedding = self.embedding_model.encode([query]).tolist()
        search_params = {"metric_type": "COSINE", "params": {"nprobe": 10}}
        results = self.collection.search(
            data=query_embedding,
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            output_fields=["content", "source", "file_type"],
        )
        docs_scores = []
        for hits in results:
            for hit in hits:
                doc = Document(
                    page_content=hit.entity.get("content"),
                    metadata={
                        "source": hit.entity.get("source"),
                        "file_type": hit.entity.get("file_type"),
                        "score": hit.score,
                    },
                )
                docs_scores.append((doc, hit.score))
        return docs_scores

    def hybrid_search(self, query: str, top_k: int = 5) -> List[Document]:
        """Hybrid search: Dense (semantic) + Sparse (BM25 keyword)"""
        dense_results = self.dense_search(query, top_k=top_k * 2)

        if self.documents:
            tokenized = [doc.page_content.lower().split() for doc in self.documents]
            bm25 = BM25Okapi(tokenized)
            bm25_scores = bm25.get_scores(query.lower().split())
            top_bm25_idx = np.argsort(bm25_scores)[::-1][:top_k * 2]
            bm25_results = [(self.documents[i], bm25_scores[i]) for i in top_bm25_idx]
        else:
            bm25_results = []

        # Reciprocal Rank Fusion
        scores = {}
        for rank, (doc, _) in enumerate(dense_results):
            key = doc.page_content[:100]
            scores[key] = scores.get(key, 0) + 1 / (rank + 60)

        for rank, (doc, _) in enumerate(bm25_results):
            key = doc.page_content[:100]
            scores[key] = scores.get(key, 0) + 1 / (rank + 60)

        all_docs = {doc.page_content[:100]: doc for doc, _ in dense_results + bm25_results}
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [all_docs[key] for key, _ in ranked]

    def get_collection_stats(self) -> dict:
        return {
            "total_entities": self.collection.num_entities,
            "collection_name": self.collection_name,
        }