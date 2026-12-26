"""Unit tests for core/script_generator.py."""

from core import script_generator
from core.script_generator import (
    _extract_id_list_ordered,
    _find_int_list_anywhere,
    _format_segments_for_prompt,
    _parse_target_seconds,
    _read_marks,
    build_script_text,
)


def test_parse_target_seconds():
    """Verify natural language duration parsing."""
    assert _parse_target_seconds("create a 2 minute reel") == 120.0
    assert _parse_target_seconds("generate a 90 second clip") == 90.0
    assert _parse_target_seconds("1.5 min summary") == 90.0
    assert _parse_target_seconds("make a short reel") is None


def test_find_int_list_anywhere():
    """Verify parsing integer arrays from diverse JSON structures."""
    assert _find_int_list_anywhere({"segment_ids": [1, 2, 3]}) == [1, 2, 3]
    assert _find_int_list_anywhere([4, 5, 6]) == [4, 5, 6]
    assert _find_int_list_anywhere({"custom_key": [7, 8]}) == [7, 8]
    assert _find_int_list_anywhere("not a list") is None


def test_extract_id_list_ordered():
    """Verify JSON parsing and out-of-range / duplicate dropping."""
    raw_json = '{"segment_ids": [2, 0, 2, 99, 1]}'
    ids = _extract_id_list_ordered(raw_json, max_id=3)
    # 2 kept, 0 kept, duplicate 2 dropped, 99 (out of range > 3) dropped, 1 kept
    assert ids == [2, 0, 1]


def test_read_marks_accepts_two_lists_or_one():
    assert _read_marks('{"best": [2, 99], "good": [0, true]}', max_id=3) == ([2], [0])
    assert _read_marks('{"best": [1]}', max_id=3) == ([1], [])
    assert _read_marks('{"segment_ids": [3, 1]}', max_id=3) == ([3, 1], [])


def test_build_script_text(sample_segments):
    """Verify joining verbatim transcript segments into script text."""
    script = build_script_text(sample_segments[:2])
    assert script.startswith("Welcome to Relent AI.")
    assert "Map-Reduce summarization." in script


def test_format_segments_for_prompt(sample_segments):
    """Verify formatting segments for LLM prompt context."""
    formatted = _format_segments_for_prompt(sample_segments)
    assert "[0]" in formatted
    assert "[1]" in formatted
    assert "(14.8s)" in formatted


def test_searches_help_a_model_that_gives_equal_scores(monkeypatch):
    texts = [
        "Your education will decide the future of this country.",
        "It is not always easy to do well in school, and life can be hard.",
        "Students who sat here 250 years ago went on to start a revolution.",
        "Do not ever give up on yourself. When you give up, you give up on your country.",
        "My mother woke me up early in the morning.",
    ]
    request = "1 minute clip about why students should not give up"
    words = script_generator._same_words_order(texts, request)
    assert words[0] == 3 and 0 not in words

    # The model puts the right one last. Words and meaning agree on it, so it wins.
    assert script_generator._agreed_order([[2, 1, 0, 3], [3, 2], [3, 1, 2, 0]], 5)[0] == 3
    assert script_generator._agreed_order([[2, 1]], 5) == [2, 1]

    assert script_generator._same_meaning_order(texts, request) == []
    monkeypatch.setattr(script_generator, "embed_query", lambda text: [1.0, 0.0])
    vectors = [[0.0, 1.0], [1.0, 1.0], [0.0, 2.0], [9.0, 1.0], [0.0, 3.0]]
    monkeypatch.setattr(script_generator, "embed_documents", lambda texts: vectors)
    assert script_generator._same_meaning_order(texts, request)[:2] == [3, 1]


def test_the_passage_that_says_the_words_of_the_request_comes_first():
    says_it = script_generator._says_it
    texts = [
        "You write your own destiny.",
        "Other people have given up on you.",
        "Do not give up on yourself. When you give up, you give up on your country.",
        "Look up at the sky and give me a hand.",
    ]
    assert says_it(texts, "1 minute clip about why students should not give up") == 2
    assert says_it(texts, "a clip about never giving up") == 2
    assert says_it(texts, "3 minute clip about the dedication of Obama") is None
    # Everybody says it, so it does not help.
    assert says_it(["We give up."] * 10, "never give up") is None


def test_a_model_that_overlooks_the_right_passage_is_corrected(monkeypatch):
    texts = [f"Passage {n} is about school and work in general." for n in range(12)]
    texts[9] = "Do not ever give up on yourself. When you give up, your country loses."
    lines = [{"start": n * 30.0, "end": n * 30 + 28, "text": t} for n, t in enumerate(texts)]
    parts = [range(n, n + 1) for n in range(12)]
    # What the local model did with the real speech: three others first, with full points.
    scores = {n: 10 if n in (3, 4, 5) else 8 if n == 9 else 7 for n in range(12)}
    monkeypatch.setattr(
        script_generator,
        "_score_batch",
        lambda batch, request, title: {i: scores[texts.index(t)] for i, t in enumerate(batch)},
    )
    monkeypatch.setattr(
        script_generator,
        "_rank",
        lambda chosen, request, title: sorted(
            range(len(chosen)), key=lambda i: -scores[texts.index(chosen[i])]
        ),
    )
    result = script_generator._score_passages(
        lines, parts, "1 minute clip about why students should not give up", 60
    )
    assert result[9] == script_generator.TOP_SCORE
