"""A reel must be made of whole passages that keep the speaker's meaning."""

import pytest

from core.passages import (
    choose_passages,
    split_passages,
    worth_from_marks,
    worth_from_scores,
)
from core.video_clipper import _merge_padded_ranges, reel_seconds


def lines(*texts, seconds=4.0, pause=0.5):
    step = seconds + pause
    return [
        {"start": i * step, "end": i * step + seconds, "text": text, "line": i}
        for i, text in enumerate(texts)
    ]


def chosen(segments, best, good=(), limit=None, target=None):
    worth = worth_from_marks(len(segments), set(best), set(good))
    return [s["line"] for s in choose_passages(segments, worth, limit, target)]


def test_nothing_marked_gives_nothing():
    assert chosen(lines("One.", "Two."), [], limit=30) == []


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
    picked = choose_passages(segments, [3.0] * 400, limit)
    assert limit * 0.85 <= reel_seconds(picked) <= limit * 1.03
    assert len(_merge_padded_ranges(picked)) == 1


def test_a_transcript_without_punctuation_adds_no_guesses():
    assert len(chosen(lines(*["no punctuation here"] * 30), [15])) <= 3


def test_a_line_longer_than_the_limit_is_still_returned():
    segments = lines("Short.", "A very long but important line.", "Short.", seconds=11.0)
    assert chosen(segments, [1], limit=5) == [1]


def test_a_reel_stays_near_the_target_unless_the_extra_speech_is_strong():
    segments = lines(*["A line of speech."] * 60, seconds=5.0)
    average = choose_passages(segments, [1.0] * 60, 69, 60)
    assert 50 <= reel_seconds(average) <= 61
    strong = lines(*["A line of speech."] * 6, seconds=5.0)
    assert len(choose_passages(strong, [3.0] * 6, 34.5, 30)) == 6


def test_a_reel_does_not_stop_on_a_line_that_announces_the_next():
    segments = lines(
        "Never give up on yourself.",
        "The story is about people who kept going.",
        "So today I want to ask all of you.",
        "What's your contribution going to be?",
    )
    assert chosen(segments, [0, 1, 2], limit=9.5) == [0, 1]
    assert chosen(segments, [0, 1, 2, 3], limit=30) == [0, 1, 2, 3]


def test_passages_cover_every_line_once_and_end_with_a_sentence():
    segments = lines(*["This starts here,", "and it ends here."] * 30, seconds=4.0)
    parts = split_passages(segments)
    assert [i for part in parts for i in part] == list(range(60))
    assert all(segments[part[-1]]["text"].endswith(".") for part in parts)
    assert len(parts) > 3


def test_scores_compare_passages_from_the_whole_video():
    segments = lines(*["A line of speech."] * 40)
    parts = [range(0, 10), range(10, 20), range(20, 30), range(30, 40)]
    worth = worth_from_scores(40, parts, {0: 9, 1: 2, 2: 3, 3: 1}, set(), set())
    picked = [s["line"] for s in choose_passages(segments, worth, 207, 180)]
    assert picked == list(range(10))


def test_a_model_that_scores_low_still_gives_its_best_passage():
    parts = [range(0, 5), range(5, 10)]
    worth = worth_from_scores(10, parts, {0: 1, 1: 4}, set(), set())
    assert worth[7] > 0 > worth[2]


def test_a_reel_that_is_far_too_short_may_use_more_cuts():
    segments = lines(*["A line of speech."] * 60, seconds=3.0)
    best = [10, 11, 12, 20, 30, 40, 50]
    short = chosen(segments, best)
    assert set(short) >= {10, 11, 12}
    assert set(chosen(segments, best, limit=34.5, target=30)) >= {10, 11, 12, 20, 30}


def test_one_piece_is_taken_when_it_is_almost_as_good():
    segments = [
        {"start": n * 5.0, "end": n * 5.0 + 4.8, "text": f"This is sentence number {n}."}
        for n in range(20)
    ]
    worth = [-0.6] * 20
    worth[4:9] = [3.0] * 5
    worth[9:12] = [1.0] * 3
    worth[16:19] = [2.0] * 3
    picked = [
        n for n, line in enumerate(segments) if line in choose_passages(segments, worth, 46, 40)
    ]
    assert picked == list(range(picked[0], picked[-1] + 1)) and set(range(4, 9)) <= set(picked)
    # The second part is much better now, so the cut is worth it.
    worth[9:12] = [-1.0] * 3
    worth[16:19] = [3.0] * 3
    picked = [
        n for n, line in enumerate(segments) if line in choose_passages(segments, worth, 46, 40)
    ]
    assert 17 in picked and 10 not in picked
