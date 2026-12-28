"""The score of a blind clip test."""

import pytest

from core.judge import AnswerError
from scripts.score_clip_test import read_judge, score


def clip(before, after):
    return {
        "before": {"ids": before, "seconds": 30.0},
        "after": {"ids": after, "seconds": 36.0},
    }


CLIPS = [
    clip(["a", "b"], ["a", "c"]),
    clip(["d"], ["d"]),
    clip(["e"], ["e", "f"]),
    {"request": "x", "error": "RuntimeError: nothing"},
]
LABELS = {"a": "same", "b": "changed", "c": "same", "d": "changed", "e": "unsure", "f": "changed"}


def test_clean_clips_and_the_length():
    done = score(CLIPS, LABELS)
    assert (done["clips"], done["places"], done["no_label"]) == (3, 6, 0)
    assert (done["clean_before"], done["clean_after"]) == (1, 1)
    assert done["longer"] == pytest.approx(1.2)


def test_the_judge_is_scored_against_the_person():
    answer = 'Sure:\n{"places": [{"id": "a", "ok": false}, {"id": "d", "ok": false}, {"id": "f", "ok": true}]}'
    done = score(CLIPS, LABELS, read_judge(answer))
    assert (done["caught"], done["changed"], done["false_warnings"], done["same"]) == (1, 3, 1, 2)
    assert (done["clean_with_judge"], done["no_answer"]) == (2, 3)


def test_an_answer_that_is_not_json_is_refused():
    with pytest.raises(AnswerError):
        read_judge("I cannot do this")
