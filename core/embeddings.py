"""Turn transcript text into vectors with Qwen3-Embedding, through a local Ollama."""

import os

EMBEDDING_BASE_URL = os.getenv("EMBEDDING_BASE_URL", "").strip() or "http://localhost:11434/v1"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "").strip() or "qwen3-embedding:0.6b"
BATCH_SIZE = 32

# Qwen3-Embedding expects an instruction on questions, but not on documents.
QUERY_PREFIX = (
    "Instruct: Given a question about a video, retrieve transcript passages that answer it\nQuery:"
)


class EmbeddingError(Exception):
    """A search setup failure with a message that is safe to show the user."""


def _embed(texts: list[str]) -> list[list[float]]:
    import openai

    vectors = []
    try:
        with openai.OpenAI(base_url=EMBEDDING_BASE_URL, api_key="local", timeout=300) as client:
            for start in range(0, len(texts), BATCH_SIZE):
                batch = texts[start : start + BATCH_SIZE]
                response = client.embeddings.create(
                    model=EMBEDDING_MODEL, input=batch, encoding_format="float"
                )
                ordered = sorted(response.data, key=lambda item: item.index)
                vectors.extend(item.embedding for item in ordered)
    except openai.NotFoundError as exc:
        raise EmbeddingError(
            f"The search model is not installed. Run: ollama pull {EMBEDDING_MODEL}"
        ) from exc
    except openai.APIConnectionError as exc:
        raise EmbeddingError(
            f"Could not reach Ollama at {EMBEDDING_BASE_URL}. Start it with: ollama serve"
        ) from exc
    except openai.OpenAIError as exc:
        raise EmbeddingError(
            "The search model failed. Check the Ollama window for details."
        ) from exc
    if len(vectors) != len(texts):
        raise EmbeddingError("The search model returned an incomplete answer.")
    return vectors


def embed_documents(texts: list[str]) -> list[list[float]]:
    return _embed(texts)


def embed_query(question: str) -> list[float]:
    return _embed([QUERY_PREFIX + question])[0]


def check_embeddings() -> None:
    """Fail before slow work starts when the search model is not ready."""
    _embed(["ready"])
