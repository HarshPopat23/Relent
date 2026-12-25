"""A reel must be made of whole passages that keep the speaker's meaning."""

import pytest

from core.passages import choose_passages
from core.video_clipper import _merge_padded_ranges, reel_seconds


def lines(*texts, seconds=4.0, pause=0.5):
    step = seconds + pause
    return [
        {"start": i * step, "end": i * step + seconds, "text": text, "line": i}
        for i, text in enumerate(texts)
    ]


def chosen(segments, best, good=(), limit=None):
    return [s["line"] for s in choose_passages(segments, set(best), set(good), limit)]


def test_nothing_marked_gives_nothing():
    assert choose_passages(lines("One.", "Two."), set(), set(), 30) == []


def test_a_condition_is_never_separated_from_its_result():
    segments = lines(
        "Your teachers believe in you.",
        "When you give up on yourself,",
        "you give up on your country.",
        "The story of America is about people who kept going.",
    )
    assert chosen(segments, [2])[:2] == [1, 2]
    assert chosen(segments, [1])[-1] >= 2


def test_a_passage_does_not_open_with_a_lost_reference():
    segments = lines(
        "Other topic.",
        "Take this medicine twice a day.",
        "But never take it with alcohol.",
        "Other topic.",
        "Other topic.",
    )
    assert 1 in chosen(segments, [2])


def test_one_story_stays_in_one_piece_and_weak_lines_are_not_added():
    segments = lines(*["A line of speech."] * 40)
    picked = chosen(segments, [2, 3, 5, 6, 7], good=[25, 26], limit=34.5)
    assert picked[0] <= 2
    assert picked[-1] >= 7
    assert picked == list(range(picked[0], picked[-1] + 1))


def test_two_strong_moments_are_both_kept():
    segments = lines(*["A line of speech."] * 60)
    picked = chosen(segments, [5, 6, 7, 40, 41, 42], limit=60)
    assert {5, 6, 7, 40, 41, 42} <= set(picked)
    assert not set(range(12, 36)) & set(picked)


@pytest.mark.parametrize("limit", [34.5, 69.0, 207.0, 690.0])
def test_the_length_limit_holds_when_everything_is_marked(limit):
    segments = lines(*["A line of speech."] * 400, seconds=3.3, pause=0.7)
    picked = choose_passages(segments, set(range(400)), set(), limit)
    assert limit * 0.85 <= reel_seconds(picked) <= limit * 1.03
    assert len(_merge_padded_ranges(picked)) == 1


def test_a_transcript_without_punctuation_adds_no_guesses():
    assert len(chosen(lines(*["no punctuation here"] * 30), [15])) <= 3


def test_a_line_longer_than_the_limit_is_still_returned():
    segments = lines("Short.", "A very long but important line.", "Short.", seconds=11.0)
    assert chosen(segments, [1], limit=5) == [1]
