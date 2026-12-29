"""The two scripts that test where a clip starts and stops."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import edge_label
import find_test

from core import finder
from core.llm import LLMError

LINES = [
    {"start": n * 5.0, "end": n * 5.0 + 4.5, "text": f"Sentence number {n + 1}."} for n in range(12)
]
WISH = "the third sentence, 30 seconds"


def test_a_local_model_gets_the_same_sheet(monkeypatch):
    said = {"request": finder.request_id(LINES, WISH), "versions": [{"first": 3, "last": 8}]}
    asked = []

    def chat(system, user, **options):
        asked.append((user, options))
        return json.dumps(said)

    monkeypatch.setattr(find_test, "chat", chat)
    made = find_test.answer(LINES, WISH, "Talk", "a-model")
    assert made["versions"] == [[3, 8]]
    assert asked[0][0] == finder.sheet(LINES, WISH, 30, "Talk")
    assert asked[0][1]["service"].model == "a-model"
    # A transcript that does not fit would lose its first lines without a warning.
    long = [{**line, "text": "many words " * 300} for line in LINES]
    assert find_test.answer(long, WISH, "Talk", "a-model") == {"error": "too long"}
    assert len(asked) == 1


def test_a_broken_answer_counts_as_wrong(monkeypatch):
    def chat(*_, **__):
        raise LLMError("It stopped.")

    monkeypatch.setattr(find_test, "chat", chat)
    broken = find_test.answer(LINES, WISH, "Talk", "a-model")
    assert "It stopped" in broken["error"]
    there = {"project": "p", "first": 3, "last": 8, "starts": [3], "ends": [8]}
    tests = [
        {**there, "request": WISH},
        {**there, "request": "another one, 30 seconds"},
        {**there, "request": "the last one, 30 seconds"},
        {"project": "p", "request": "pasta, 30 seconds"},
    ]
    answers = {
        find_test.key(tests[0]): {"versions": [[2, 8], [3, 8]], "took": 2.0},
        find_test.key(tests[1]): broken,
        find_test.key(tests[2]): {"error": "too long"},
        find_test.key(tests[3]): {"versions": [], "took": 1.0},
    }
    text = find_test.score(tests, answers, {"p": LINES})
    assert "in the video: 2" in text and "good both: 0%" in text and "versions: 50%" in text
    assert "says so: 1 of 1" in text and "too long for the model: 1, errors: 1" in text


@pytest.mark.parametrize(("first", "last", "before", "after"), [(1, 2, 0, 2), (5, 12, 2, 0)])
def test_the_page_shows_the_clip_and_what_is_around_it(first, last, before, after):
    wish = {"id": "E01", "request": "a </script> trick", "first": first, "last": last}
    made = edge_label.case(LINES, wish, "E01.mp3")
    assert made["lines"][0] == LINES[first - 1]["text"] and len(made["lines"]) == last - first + 1
    assert (len(made["before"]), len(made["after"])) == (before, after)
    assert "a </script> trick" not in edge_label.page([made])
