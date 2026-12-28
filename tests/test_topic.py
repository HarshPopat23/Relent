"""The clip must be about what the user asked for."""

import pytest

from core import script_generator
from core.llm import LLMError
from core.topic import Topic, keep_to_topic
from scripts.topic_test import right_place, score

FILLER = [
    "We drove to the office in the morning.",
    "The team was waiting near the door.",
    "Nobody had slept very much that week.",
    "Our manager opened a big map.",
    "She had marked three small villages.",
    "Then we all drank some coffee.",
]
SUNSET = [
    "Think about the word sunset.",
    "The sun does not set, the earth turns.",
    "But sunset is much more poetic than rotation.",
    "Nobody writes songs about the rotation of a planet.",
]


def transcript(*texts: str, seconds: float = 5.0) -> list[dict]:
    return [
        {"text": text, "start": n * seconds, "end": (n + 1) * seconds - 0.1}
        for n, text in enumerate(texts)
    ]


VIDEO = transcript(*FILLER, *FILLER, *SUNSET, *FILLER, *FILLER)
RIGHT = set(range(12, 16))
WISH = "why sunset is more poetic than rotation, 20 seconds"


def never(chosen, place):
    return False


def always(chosen, place):
    return True


def test_a_clip_without_the_words_moves_to_the_place_that_says_them():
    lines, reason = keep_to_topic(VIDEO, [0, 1, 2, 3], WISH, 20, never)
    assert reason == "words"
    assert len(RIGHT & set(lines)) >= 3


def test_a_clip_that_says_the_words_stays_as_it_is():
    assert keep_to_topic(VIDEO, sorted(RIGHT), WISH, 20, always) == (sorted(RIGHT), "")


def test_the_words_also_find_a_place_when_the_model_found_nothing():
    lines, reason = keep_to_topic(VIDEO, [], WISH, 20, never)
    assert reason == "words" and RIGHT & set(lines)


@pytest.mark.parametrize("wish", ["how to cook pasta", "the price of coffee in Paris", ""])
def test_a_topic_that_is_not_in_the_video_finds_nothing(wish):
    assert keep_to_topic(VIDEO, [], wish, 20, always) == ([], "")


def test_one_shared_word_is_not_enough_to_leave_the_place_of_the_model():
    wish = "the map with the treasure of the pirates, 20 seconds"
    chosen = [18, 19, 20, 21]
    video = [line if n != 21 else {**line, "text": "We went on."} for n, line in enumerate(VIDEO)]
    assert keep_to_topic(video, [12, 13, 14, 15], wish, 20, never)[0] == [12, 13, 14, 15]
    assert keep_to_topic(video, chosen, wish, 20, never)[0] == chosen


def test_with_weak_words_the_model_and_the_meaning_decide():
    wish = "how the manager opened a map of the villages, 20 seconds"
    video = transcript(*SUNSET, "We rested.", *FILLER, "We rested.", *SUNSET)
    assert keep_to_topic(video, [0, 1, 2, 3], wish, 20, never) == ([0, 1, 2, 3], "")
    lines, reason = keep_to_topic(video, [0, 1, 2, 3], wish, 20, always)
    assert reason == "agreed" and 8 in lines


def test_a_clip_that_reaches_the_topic_too_late_starts_later():
    said = "My senior thesis had ninety pages, and a thesis with ninety pages is huge."
    late = transcript(*FILLER, said, *FILLER * 3)
    wish = "my senior thesis with ninety pages"
    lines, reason = keep_to_topic(late, list(range(7)), wish, 30, never)
    assert reason == "late" and lines[0] >= 5 and 6 in lines and lines[-1] > 8


def test_a_wish_without_a_topic_or_a_length_or_with_a_long_length_changes_nothing():
    chosen = [0, 1, 2, 3]
    for wish, seconds in (("the best and funniest moments", 20), (WISH, None), (WISH, 300)):
        assert keep_to_topic(VIDEO, chosen, wish, seconds, always) == (chosen, "")


def test_the_place_has_whole_sentences_and_the_right_length():
    video = transcript(*FILLER, "So the word", "sunset is poetic.", *SUNSET, *FILLER)
    place = Topic(video, WISH).best_place(20)
    assert place[0] != 7 and video[place[-1]]["text"].endswith(".")
    assert 15 <= video[place[-1]]["end"] - video[place[0]]["start"] <= 23


def test_the_length_in_the_request_is_not_a_topic():
    video = transcript(*FILLER, "It took 30 seconds.", *FILLER)
    assert not Topic(video, "make a 30 second clip").worth


def test_the_other_place_needs_both_votes(monkeypatch):
    chosen, place, asked = [0, 1], range(12, 14), []
    votes = script_generator._both_prefer(VIDEO, WISH, "")

    def rank(texts, *_):
        asked.append(texts)
        return [1, 0]

    monkeypatch.setattr(script_generator, "_rank", rank)
    monkeypatch.setattr(script_generator, "_same_meaning_order", lambda *_: [0, 1])
    assert not votes(chosen, place) and not asked
    monkeypatch.setattr(script_generator, "_same_meaning_order", lambda *_: [])
    assert not votes(chosen, place)
    monkeypatch.setattr(script_generator, "_same_meaning_order", lambda *_: [1, 0])
    assert votes(chosen, place) and "sunset" in asked[0][1]
    # The place is before the clip here, so it is the first text.
    assert not votes([20, 21], place)

    def fails(*_):
        raise LLMError("no")

    monkeypatch.setattr(script_generator, "_rank", fails)
    assert not votes(chosen, place)


def test_low_scores_do_not_end_the_search(monkeypatch):
    monkeypatch.setattr(
        script_generator, "_score_batch", lambda texts, *_: dict.fromkeys(range(len(texts)), 2)
    )
    lines, info = script_generator.select_segments_with_info(VIDEO, WISH)
    assert info["topic"] == "words" and info["model_lines"] == []
    assert RIGHT & {line["line"] for line in lines}
    assert "words" in script_generator.describe_range(60, 80, VIDEO, info)
    lines, info = script_generator.select_segments_with_info(VIDEO, "cooking pasta, 20 seconds")
    assert lines == [] and info["topic"] == ""


def test_the_score_of_the_topic_test():
    test = {"group": "new", "project": "p", "request": WISH, "first": 13, "last": 16}
    assert right_place(VIDEO, [12, 13, 14], test)
    assert not right_place(VIDEO, [0, 1, 12], test)
    nothing = {"group": "none", "project": "p", "request": "pasta"}
    assert right_place(VIDEO, [], nothing) and not right_place(VIDEO, [1], nothing)
    table = score(
        [
            {**test, "model_right": False, "right": True, "moved": "words"},
            {**nothing, "error": "LLMError: no"},
        ]
    )
    assert "moved by words: 1, fixed 1, broken 0" in table and "1 (50%)" in table
