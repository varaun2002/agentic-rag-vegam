import os
from pathlib import Path
from typing import List, Dict, Any
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    UnstructuredPowerPointLoader,
    UnstructuredExcelLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter


class DocumentLoader:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""],
        )
        self.supported_extensions = {
            ".pdf": self._load_pdf,
            ".docx": self._load_docx,
            ".doc": self._load_docx,
            ".pptx": self._load_pptx,
            ".ppt": self._load_pptx,
            ".xlsx": self._load_excel,
            ".xls": self._load_excel,
            ".txt": self._load_text,
        }

    def load_file(self, file_path: str) -> List[Document]:
        path = Path(file_path)
        ext = path.suffix.lower()
        if ext not in self.supported_extensions:
            raise ValueError(f"Unsupported file type: {ext}")
        try:
            docs = self.supported_extensions[ext](file_path)
            for doc in docs:
                doc.metadata.update({
                    "source": str(path.name),
                    "file_type": ext,
                    "file_path": str(file_path),
                })
            chunks = self.text_splitter.split_documents(docs)
            print(f"✅ Loaded {path.name}: {len(docs)} pages → {len(chunks)} chunks")
            return chunks
        except Exception as e:
            print(f"❌ Error loading {path.name}: {e}")
            return []

    def load_directory(self, directory: str) -> List[Document]:
        all_chunks = []
        path = Path(directory)
        files = [f for f in path.rglob("*") if f.suffix.lower() in self.supported_extensions]
        print(f"📁 Found {len(files)} files in {directory}")
        for file in files:
            chunks = self.load_file(str(file))
            all_chunks.extend(chunks)
        print(f"📊 Total chunks: {len(all_chunks)}")
        return all_chunks

    def _load_pdf(self, path: str) -> List[Document]:
        return PyPDFLoader(path).load()

    def _load_docx(self, path: str) -> List[Document]:
        return Docx2txtLoader(path).load()

    def _load_pptx(self, path: str) -> List[Document]:
        return UnstructuredPowerPointLoader(path).load()

    def _load_excel(self, path: str) -> List[Document]:
        return UnstructuredExcelLoader(path, mode="elements").load()

    def _load_text(self, path: str) -> List[Document]:
        return TextLoader(path).load()