"""Relent AI - Vector Store & Embeddings Engine.

Manages local Chroma vector database indexing and similarity retrieval.
"""

import os
import sys

# Ensure UTF-8 output
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def safe_print(text: str = "") -> None:
    try:
        print(text)
    except Exception:
        try:
            encoding = sys.stdout.encoding or "utf-8"
            print(str(text).encode(encoding, errors="replace").decode(encoding, errors="replace"))
        except Exception:
            pass


CHROMA_DIR = "vector_db"
COLLECTION_NAME = "meeting_transcript"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

os.makedirs(CHROMA_DIR, exist_ok=True)


def get_embeddings():
    """Load the embedding model, falling back to Chroma's ONNX all-MiniLM-L6-v2 if torch fails."""
    try:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": device},
            encode_kwargs={"normalize_embeddings": True},
        )
    except Exception:
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
        from langchain_core.embeddings import Embeddings

        class _OnnxMiniLMEmbeddings(Embeddings):
            def __init__(self):
                self._ef = DefaultEmbeddingFunction()

            def embed_documents(self, texts: list[str]) -> list[list[float]]:
                return [[float(x) for x in vec] for vec in self._ef(texts)]

            def embed_query(self, text: str) -> list[float]:
                return [float(x) for x in self._ef([text])[0]]

        return _OnnxMiniLMEmbeddings()


def build_vector_store(transcript: str):
    """Create and persist a Chroma vector store from a transcript."""
    from langchain_chroma import Chroma
    from langchain_core.documents import Document
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    safe_print("Building vector store...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )

    chunks = splitter.split_text(transcript) if transcript.strip() else ["No transcript available."]

    documents = [
        Document(
            page_content=chunk,
            metadata={"chunk_index": i},
        )
        for i, chunk in enumerate(chunks)
    ]

    embeddings = get_embeddings()

    # Reset existing collection if it exists to ensure fresh context for the new video
    try:
        existing = Chroma(
            collection_name=COLLECTION_NAME,
            persist_directory=CHROMA_DIR,
            embedding_function=embeddings,
        )
        existing.delete_collection()
    except Exception:
        pass

    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR,
    )

    safe_print(f"Vector store created with {len(documents)} chunks.")

    return vector_store


def load_vector_store():
    """Load an existing Chroma vector store."""
    from langchain_chroma import Chroma

    embeddings = get_embeddings()

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )

    return vector_store


def get_retriever(
    vector_store,
    k: int = 4,
):
    """Return a retriever for similarity search."""
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )
