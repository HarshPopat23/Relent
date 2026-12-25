"""Transcript embeddings, tested through the real OpenAI SDK against a local server."""

import pytest

from core import embeddings


def test_documents_keep_their_order_across_batches(fake_openai):
    texts = ["acid " * (i % 5) for i in range(70)]
    vectors = embeddings.embed_documents(texts)
    assert [vector[0] for vector in vectors] == [float(i % 5) for i in range(70)]
    assert [len(request["input"]) for request in fake_openai.requests] == [32, 32, 6]
    assert {request["model"] for request in fake_openai.requests} == {"qwen3-embedding:0.6b"}


def test_only_questions_carry_the_instruction(fake_openai):
    embeddings.embed_documents(["Acids donate protons."])
    embeddings.embed_query("What do acids do?")
    document, question = (request["input"][0] for request in fake_openai.requests)
    assert document == "Acids donate protons."
    assert question.startswith("Instruct: ")
    assert question.endswith("\nQuery:What do acids do?")


def test_missing_model_and_stopped_ollama_are_explained(fake_openai, monkeypatch):
    fake_openai.replies = {"qwen3-embedding:0.6b": 404}
    with pytest.raises(embeddings.EmbeddingError, match="ollama pull qwen3-embedding:0.6b"):
        embeddings.check_embeddings()
    monkeypatch.setattr(embeddings, "EMBEDDING_BASE_URL", "http://127.0.0.1:9/v1")
    with pytest.raises(embeddings.EmbeddingError, match="ollama serve"):
        embeddings.check_embeddings()


def test_videos_are_not_processed_while_search_is_unavailable(fake_openai, monkeypatch):
    import main

    monkeypatch.setattr("main.process_input", lambda source: pytest.fail("must not start"))
    fake_openai.replies = {"qwen3-embedding:0.6b": 404}
    with pytest.raises(embeddings.EmbeddingError):
        main.run_pipeline("video.mp4")
