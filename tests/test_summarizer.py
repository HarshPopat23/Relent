"""Unit tests for core/summarizer.py."""

from core import summarizer
from core.summarizer import (
    about,
    generate_subtitle,
    generate_title,
    split_transcript,
    summarize,
)


def test_split_transcript():
    """Verify recursive character text splitting behavior."""
    long_text = "Relent AI is an open source video intelligence tool. " * 200
    chunks = split_transcript(long_text)
    assert len(chunks) > 1
    assert all(isinstance(c, str) for c in chunks)


def test_summarizer_empty_guards():
    """Verify safe fallback strings on empty transcripts."""
    assert summarize("") == "No transcript content available to summarize."
    assert summarize("   ") == "No transcript content available to summarize."
    assert generate_title("") == "Untitled Video"
    assert generate_subtitle("") == "No description available"


def test_a_short_transcript_is_summarized_once_with_a_length_limit(monkeypatch):
    calls = []
    monkeypatch.setattr(summarizer, "chat", lambda *args: calls.append(args) or "summary")
    assert summarize("word " * 300) == "summary"
    [(system, user)] = calls
    assert "at most 100 words" in system
    assert user.split() == ["word"] * 300


def test_a_long_transcript_is_summarized_in_parts(monkeypatch):
    calls = []
    monkeypatch.setattr(summarizer, "chat", lambda *args: calls.append(args) or "part")
    summarize("One more sentence here. " * 400)
    assert len(calls) > 2
    assert "at most 500 words" in calls[-1][0]


def test_the_ai_gets_the_name_and_the_start_of_the_summary():
    text = about("Back to school", "# Overview\nThe **president** speaks to students.\n* One point")
    assert text == "Back to school. The president speaks to students. One point"
    assert about("Talk", "") == "Talk"
    assert len(about("Talk", "word " * 500)) < 420
