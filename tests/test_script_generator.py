"""Unit tests for core/script_generator.py."""

import pytest

from core.script_generator import (
    _extract_id_list_ordered,
    _find_int_list_anywhere,
    _format_segments_for_prompt,
    _keep_passages,
    _parse_target_seconds,
    build_script_text,
)
from core.video_clipper import reel_seconds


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


def lines(*texts, seconds=3.0, pause=0.5):
    step = seconds + pause
    return [
        {"start": i * step, "end": i * step + seconds, "text": text} for i, text in enumerate(texts)
    ]


def kept_text(segments, picks, target=None):
    chosen = _keep_passages(segments, [segments[i] for i in picks], target)
    return [segment["text"] for segment in chosen]


def test_requested_length_is_respected(sample_segments):
    """Segments last 14.8, 30.2, 44.5 and 29.5 seconds."""
    kept = _keep_passages(sample_segments, sample_segments, target_seconds=40.0)
    assert sum(s["end"] - s["start"] for s in kept) == pytest.approx(45.0, abs=0.1)


def test_a_condition_is_never_separated_from_its_result():
    segments = lines(
        "No one's written your destiny for you.",
        "Your teachers believe in you, and so do I.",
        "When you give up on yourself,",
        "you give up on your country.",
        "The story of America is about people who kept going.",
        seconds=5.0,
    )
    assert kept_text(segments, [3]) == [segments[2]["text"], segments[3]["text"]]
    assert kept_text(segments, [2]) == [segments[2]["text"], segments[3]["text"]]


def test_a_line_that_starts_with_a_joining_word_brings_the_line_before():
    segments = lines(
        "Take this medicine twice a day.",
        "But never take it with alcohol.",
        "Any questions?",
        seconds=5.0,
    )
    assert kept_text(segments, [1]) == [segments[0]["text"], segments[1]["text"]]


def test_a_passage_that_does_not_fit_is_left_out_whole():
    segments = lines("First point.", "If it rains,", "we stay home.", "Last point.", seconds=5.0)
    kept = kept_text(segments, [0, 2, 3], target=10)
    assert kept == ["First point.", "Last point."]


def test_short_pieces_and_single_gaps_do_not_leave_choppy_cuts():
    segments = lines("One.", "Two.", "Three.", "Four.", "Five.", seconds=2.0)
    assert kept_text(segments, [0]) == ["One.", "Two."]
    assert kept_text(segments, [0, 3]) == ["One.", "Two.", "Three.", "Four.", "Five."]


def test_a_transcript_without_punctuation_adds_no_guesses():
    segments = lines(*["no punctuation here"] * 30, seconds=5.0)
    assert len(kept_text(segments, [15])) == 1


def test_requested_length_counts_padding_and_pauses():
    segments = lines(*["A full sentence."] * 40, seconds=3.0, pause=2.0)
    kept = _keep_passages(segments, segments[::3], target_seconds=30.0)
    assert 25 <= reel_seconds(kept) <= 34.5


def test_a_long_silence_is_not_bridged():
    segments = lines("If it rains,", "we stay home.", seconds=5.0, pause=30.0)
    assert kept_text(segments, [1]) == ["we stay home."]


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
