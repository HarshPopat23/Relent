"""A clip starts where its thought starts, and stops after its point."""

import json

import pytest

from core import edges, judge, script_generator
from core.llm import LLMError
from core.meaning import Edit
from core.thoughts import PROTECTS, whole_thoughts

STORY = [
    "We talked about food for a while.",
    "Then the waiter brought the bill.",
    "Now let me tell you about my phone.",
    "I kept it on my desk every day.",
    "My work was slow and I made mistakes.",
    "One morning I left the phone in the kitchen.",
    "I finished everything before lunch.",
    "Now, my sister is a painter.",
    "She lives in a small house.",
    "Right.",
    "Her garden has nine trees.",
]
WISH = "leaving the phone in the kitchen, 25 seconds"


def transcript(texts: list[str]) -> list[dict]:
    return [{"text": t, "start": n * 5.0, "end": n * 5.0 + 4.9} for n, t in enumerate(texts)]


VIDEO = transcript(STORY)


def clean(*asked) -> tuple[list[int], bool]:
    """(the lines from the best start to the best stop, True when there is a new piece)."""
    pieces = edges._pieces(*asked, *[""] * (5 - len(asked)))
    return (list(range(pieces[0][0], pieces[0][1] + 1)), True) if pieces else (asked[1], False)


@pytest.fixture
def model(monkeypatch):
    """The answers of the model, one after another. A question is kept in the list "asked"."""
    asked, answers = [], []

    def chat(system, user, **options):
        asked.append((user, options))
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return json.dumps(answer)

    monkeypatch.setattr(edges, "chat", chat)
    monkeypatch.setattr(edges, "EDGE_MODE", "lines")
    return asked, answers


def test_the_model_moves_the_start_and_the_stop(model):
    asked, answers = model
    answers.append({"point": "work", "first": 3, "last": 7})
    lines, moved = clean(VIDEO, [1, 2, 3, 4, 5], WISH, 25, "My phone")
    assert (lines, moved) == ([2, 3, 4, 5, 6], True)
    question = asked[0][0]
    assert "[3] " in question and "about 25 seconds" in question and "My phone" in question
    # The length is a separate line, and not a part of the topic.
    assert "in the kitchen\n" in question


def test_the_model_can_only_choose_safe_lines(model):
    asked, answers = model
    answers.append({"point": "", "first": 3, "last": 10})
    lines, _ = clean(VIDEO, [2, 3, 4, 5], WISH, 25)
    allowed = asked[0][1]["json_schema"]["properties"]["last"]["enum"]
    assert 10 not in allowed and lines[-1] != 9 and lines[0] == 2


@pytest.mark.parametrize("answer", [LLMError("no"), {"first": "x"}, {"first": 7, "last": 3}, []])
def test_without_a_good_answer_the_rules_decide(model, answer):
    model[1].append(answer)
    lines, moved = clean(VIDEO, [2, 3, 4, 5], WISH, 25)
    assert moved and 5 in lines and lines == list(range(lines[0], lines[-1] + 1))


def test_two_questions_and_whole_clips(model, monkeypatch):
    asked, answers = model
    choice = edges.Choice(VIDEO, [2, 3, 4, 5], WISH, 25)
    answers += [{"point": "", "first": 3}, {"point": "", "last": 7}]
    assert edges.ask(choice, mode="two") == {"first": 2, "last": 6}
    versions = choice.versions()
    answers.append({"best": 2})
    assert edges.ask(choice, mode="clips", model="other") == {"piece": versions[1]}
    assert asked[-1][1]["service"].model == "other"
    assert edges.ask(choice, mode="off") == {} and len(asked) == 3
    assert choice.best(piece=versions[1], vote=50) == versions[1]


def test_a_long_clip_or_one_without_a_length_stays_the_same(model):
    for seconds in (None, 300):
        assert clean(VIDEO, [2, 3], WISH, seconds) == ([2, 3], False)
    assert clean(VIDEO, [], WISH, 25) == ([], False) and not model[0]


def test_a_second_place_goes_when_the_request_has_one_topic(model):
    model[1].append({"point": "", "first": 3, "last": 7})
    assert clean(VIDEO, [3, 4, 5, 10], WISH, 25)[0] == [2, 3, 4, 5, 6]
    two = "the phone in the kitchen and her garden with nine trees, 25 seconds"
    assert clean(VIDEO, [3, 4, 5, 10], two, 25) == ([3, 4, 5, 10], False)


def test_a_clip_does_not_stop_before_the_question_if_it_is_true():
    video = transcript(["They say you hit him on the set.", "Is that true?", "No, never.", "Good."])
    choice = edges.Choice(video, [0], "hitting him on the set, 10 seconds", 10)
    assert choice.pieces and all(last != 0 for _, last in choice.pieces)


def test_after_the_new_edges_only_lines_that_protect_the_meaning_are_added():
    video = transcript(
        ["She lives in a house.", "It is old.", "But I like it.", "Bye now, my friends."]
    )
    assert len(whole_thoughts(video, [1])[0]) > 1
    assert whole_thoughts(video, [1], PROTECTS) == ([1], {})


def test_finish_clip_does_both_steps(model):
    model[1].append({"point": "", "first": 3, "last": 7})
    assert edges.finish_clip(VIDEO, [3, 4, 5], WISH, 25) == ([2, 3, 4, 5, 6], {})


def test_other_versions_need_no_other_question(model):
    asked, answers = model
    answers.append({"point": "work", "first": 3, "last": 7})
    versions = [version.lines for version in edges.clip_versions(VIDEO, [3, 4, 5], WISH, 25)]
    assert versions[0] == [2, 3, 4, 5, 6] and len(versions) == edges.VERSIONS and len(asked) == 1
    for number, lines in enumerate(versions):
        for other in versions[:number]:
            assert abs(lines[0] - other[0]) + abs(lines[-1] - other[-1]) >= edges.APART
    # A clip that keeps its cuts has only one version.
    assert len(edges.clip_versions(VIDEO, [2, 3], WISH, None)) == 1


def test_a_second_reading_counts_and_adds_another_place(model):
    _, answers = model
    choice = edges.one_place(VIDEO, [3, 4, 5], WISH, 25)
    assert choice.ranked(seen=(2, 6)).index((2, 6)) < choice.ranked().index((2, 6))
    answers.append({"point": "work", "first": 3, "last": 7})
    found = edges.clip_versions(VIDEO, [3, 4, 5], WISH, 25, "", ((2, 6), (7, 10)))
    assert (found[0].lines[0], found[0].lines[-1]) == (2, 6) and not found[0].read
    # The reading at the same lines is not shown two times. The other place is.
    other = [version for version in found if version.read]
    assert [version.lines[0] for version in other] == [7] and len(found) <= edges.VERSIONS


def test_only_a_second_reading_found_the_topic(model):
    asked, _ = model
    found = edges.clip_versions(VIDEO, [], WISH, 25, "", ((2, 6), (3, 3)))
    # One line of five seconds is too short to be a version.
    assert [(v.lines[0], v.lines[-1], v.read) for v in found] == [(2, 6, True)] and not asked
    assert edges.clip_versions(VIDEO, [], WISH, 25) == []


def test_a_trained_model_gets_the_question_that_it_learned(model, monkeypatch):
    asked, answers = model
    monkeypatch.setattr(edges, "EDGE_MODE", "trained")
    answers.append({"first": 3, "last": 7})
    lines, _ = clean(VIDEO, [3, 4, 5], WISH, 25, "My phone")
    assert lines == [2, 3, 4, 5, 6]
    question, options = asked[0]
    choice = edges.one_place(VIDEO, [3, 4, 5], WISH, 25)
    assert question == edges.lines_question(choice, "My phone")
    assert options["json_schema"]["required"] == ["first", "last"]


def test_the_topic_is_the_same_in_every_way_to_ask():
    for request in ("30 second clip about the gym", "the gym, 30 seconds", "Clip about the gym"):
        assert edges.topic_of(request) == "the gym"


def _edit() -> Edit:
    timeline = {
        "rate": "10",
        "length": 550,
        "next_id": 2,
        "clips": [{"id": 1, "in": 150, "out": 300}],
    }
    return Edit(timeline, VIDEO)


def test_claude_can_repair_a_clumsy_end_without_calling_it_wrong():
    edit = _edit()
    ids = list(judge.by_id(edit))
    answer = [
        {"id": key, "ok": True, "clumsy": "It stops too early", "bring_back": [7]} for key in ids
    ]
    found = judge.state(edit, judge.read_answer(json.dumps({"places": answer}), edit))["found"]
    assert found and all(item["clumsy"] and "believes" not in item for item in found)
    assert judge.repairs({"found": found})[0] == {6}
    # Without a repair there is nothing to show.
    answer = [{"id": key, "ok": True, "clumsy": "Hm"} for key in ids]
    assert set(judge.read_answer(json.dumps({"places": answer}), edit).values()) == {None}


def test_a_second_look_finds_a_passage_that_the_first_one_missed(monkeypatch):
    video = transcript(STORY * 4)
    calls = []

    def score(texts, *_):
        calls.append(len(texts))
        yes = 9 if len(calls) > 1 else 1
        return {n: yes if "kitchen" in text else 0 for n, text in enumerate(texts)}

    monkeypatch.setattr(script_generator, "_score_batch", score)
    monkeypatch.setattr(script_generator, "_same_meaning_order", lambda *_: [])
    monkeypatch.setattr(script_generator, "_mark_lines", lambda *_: (set(), set()))
    lines, _ = script_generator.select_segments_with_info(video, "the kitchen, 20 seconds")
    assert len(calls) == 2 and any("kitchen" in line["text"] for line in lines)
    monkeypatch.setattr(
        script_generator, "_score_batch", lambda texts, *_: dict.fromkeys(range(len(texts)), 2)
    )
    assert script_generator.select_segments_with_info(video, "the kitchen, 20 seconds")[0] == []
