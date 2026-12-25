"""Transcript search and Q&A with the real sqlite-vec extension."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from core import vector_store
from core.embeddings import EmbeddingError
from core.rag_engine import ask_question, build_rag_chain
from core.vector_store import build_vector_store, search_transcript


def topic(word):
    """One part of about 400 characters, so each topic becomes its own row."""
    return (f"This is about the {word} topic. " * 14).strip() + " "


TRANSCRIPT = topic("acid") + topic("metal") + topic("base") + topic("salt")


@pytest.fixture(autouse=True)
def database(tmp_path, monkeypatch, fake_openai):
    folder = tmp_path / "index"
    monkeypatch.setattr(vector_store, "DATABASE_DIR", folder)
    return vector_store.vector_db_path("cli")


def test_search_finds_the_matching_part():
    build_vector_store(TRANSCRIPT)
    [part] = search_transcript("Tell me about metal", k=1)
    assert "metal" in part


def test_results_follow_the_video_order():
    build_vector_store(TRANSCRIPT)
    parts = search_transcript("salt salt acid", k=2)
    assert "acid" in parts[0]
    assert "salt" in parts[1]


def test_a_new_video_replaces_the_old_one_even_with_another_vector_size(fake_openai):
    build_vector_store(TRANSCRIPT)
    fake_openai.vector = lambda text: [1.0, 0.0]
    build_vector_store("A completely new video.")
    assert search_transcript("anything", k=4) == ["A completely new video."]


def test_a_failed_build_keeps_the_old_index(fake_openai):
    build_vector_store("Acid video.")
    fake_openai.replies = {"qwen3-embedding:0.6b": 404}
    with pytest.raises(EmbeddingError):
        build_vector_store("Second video.")
    fake_openai.replies = {}
    assert search_transcript("acid") == ["Acid video."]


def test_search_works_from_many_threads():
    build_vector_store(TRANSCRIPT)
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(search_transcript, ["acid"] * 24))
    assert all("acid" in parts[0] for parts in results)


def test_the_file_is_closed_after_use(database):
    build_vector_store(TRANSCRIPT)
    search_transcript("acid")
    database.unlink()  # Windows refuses this while a connection is open.


def test_answers_use_the_matching_transcript(fake_openai):
    chain = build_rag_chain(TRANSCRIPT)
    assert ask_question(chain, "What about acid?") == "answer"
    message = fake_openai.requests[-1]["messages"][1]["content"]
    assert "acid topic" in message
    assert message.endswith("User request: What about acid?")


def test_an_empty_transcript_can_still_be_searched():
    build_vector_store("")
    assert search_transcript("anything") == ["No transcript available."]
