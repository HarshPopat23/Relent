"""Splitting long text."""

import pytest

from utils.text import split_text


def test_parts_respect_the_size_and_keep_every_sentence():
    sentences = [f"Sentence number {i} is here." for i in range(200)]
    parts = split_text(" ".join(sentences), size=300, overlap=60)
    assert all(len(part) <= 300 for part in parts)
    assert all(any(sentence in part for part in parts) for sentence in sentences)


def test_neighbouring_parts_overlap_by_whole_sentences():
    first, second = split_text("Aaaa aaaa. Bbbb bbbb. Cccc cccc.", size=24, overlap=12)
    assert first == "Aaaa aaaa. Bbbb bbbb."
    assert second == "Bbbb bbbb. Cccc cccc."


@pytest.mark.parametrize("text", ["word " * 500, "x" * 2500])
def test_text_without_punctuation_is_still_split(text):
    parts = split_text(text, size=500, overlap=50)
    assert len(parts) >= 5
    assert all(len(part) <= 500 for part in parts)
    assert "".join(parts).replace(" ", "").count(text[0]) >= text.count(text[0])


def test_short_and_empty_text():
    assert split_text("Just one.", 100, 10) == ["Just one."]
    assert split_text("  ", 100, 10) == []
