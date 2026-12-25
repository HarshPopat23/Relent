"""Relent AI - Vector Store & Embeddings Engine.

Manages local Chroma vector database indexing and similarity retrieval.
"""

import os
import sys

from core import embeddings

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

os.makedirs(CHROMA_DIR, exist_ok=True)


class _Embeddings:
    """The two methods Chroma calls."""

    embed_documents = staticmethod(embeddings.embed_documents)
    embed_query = staticmethod(embeddings.embed_query)


def get_embeddings():
    return _Embeddings()


def build_vector_store(transcript: str):
    """Create and persist a Chroma vector store from a transcript."""
    from langchain_chroma import Chroma

    from utils.text import split_text

    safe_print("Building vector store...")

    chunks = (
        split_text(transcript, size=500, overlap=50)
        if transcript.strip()
        else ["No transcript available."]
    )

    metadatas = [{"chunk_index": i} for i in range(len(chunks))]

    embedding_function = get_embeddings()

    # Reset existing collection if it exists to ensure fresh context for the new video
    try:
        existing = Chroma(
            collection_name=COLLECTION_NAME,
            persist_directory=CHROMA_DIR,
            embedding_function=embedding_function,
        )
        existing.delete_collection()
    except Exception:
        pass

    vector_store = Chroma.from_texts(
        texts=chunks,
        embedding=embedding_function,
        metadatas=metadatas,
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR,
    )

    safe_print(f"Vector store created with {len(chunks)} chunks.")

    return vector_store


def load_vector_store():
    """Load an existing Chroma vector store."""
    from langchain_chroma import Chroma

    embedding_function = get_embeddings()

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR,
        embedding_function=embedding_function,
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
