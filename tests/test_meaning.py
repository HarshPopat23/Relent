"""Does a cut change what the speaker said?"""

import json
from fractions import Fraction
from pathlib import Path

import pytest

from core import meaning
from core.llm import LLMError, Service, chat
from core.review import make_clip_proposal, make_proposal, move_edges, warnings
from core.timeline import new_timeline

MODEL = Service("http://localhost:11434/v1", "", "small")
CASES = json.loads(
    (Path(__file__).parent.parent / "scripts" / "meaning_cases.json").read_text(encoding="utf-8")
)


def make_lines(*texts):
    return [{"start": n * 2.0, "end": n * 2 + 1.8, "text": text} for n, text in enumerate(texts)]


LINES = make_lines(
    "Welcome back.",
    "You should quit your job.",
    "It is a big step.",
    "But only with two years of savings.",
    "My sister did it.",
    "Now to the next question.",
    "Thank you.",
)
TIMELINE = new_timeline(Fraction(25), 14)


def answer(line, changed=True, rule="condition"):
    return json.dumps(
        {
            "listener_believes": "Everybody should quit.",
            "speaker_meant": "Only people with savings.",
            "lost_line": line,
            "rule": rule,
            "changed": changed,
        }
    )


def cut(first, last):
    op = {"type": "remove", "in": first * 50, "out": last * 50 + 47}
    edits = [{"op": op, "label": f"Cut lines {first + 1} to {last + 1}"}]
    return make_proposal(TIMELINE, 0, LINES, edits, "Cut it")


def test_the_test_cuts_are_complete():
    assert len(CASES) == len({case["id"] for case in CASES}) == 60
    assert sum(case["changed"] for case in CASES) == 30
    for case in CASES:
        first, last = case["cut"]
        assert 0 <= first <= last < len(case["lines"])
        if case["changed"]:
            assert first <= case["lost_line"] <= last and case["rule"] in meaning.REASONS


def test_the_word_checks_stay_useful():
    caught = wrong = 0
    for case in CASES:
        old = list(range(len(case["lines"])))
        new = [line for line in old if not case["cut"][0] <= line <= case["cut"][1]]
        found = bool(warnings(old, new, [{"text": text} for text in case["lines"]]))
        caught += found and case["changed"]
        wrong += found and not case["changed"]
    assert caught >= 21 and wrong <= 4


def test_each_cut_is_shown_with_the_lines_around_it():
    [place] = meaning.places(list(range(7)), [0, 1, 4, 5, 6])
    text = meaning.listing(place, LINES)
    assert text.splitlines()[:4] == [
        "1 KEPT Welcome back.",
        "2 KEPT You should quit your job.",
        "3 CUT It is a big step.",
        "4 CUT But only with two years of savings.",
    ]
    # A long cut is shown at both ends, and only next to a kept line.
    [long] = meaning.places(list(range(100)), [*range(20), *range(80, 100)])
    assert [line for line, kept in long if not kept] == [*range(20, 30), -1, *range(70, 80)]
    [start] = meaning.places(list(range(50)), list(range(40, 50)))
    assert [line for line, kept in start if not kept] == [-1, *range(30, 40)]
    # Two cuts are two questions, and nothing is asked without a cut.
    assert len(meaning.places(list(range(9)), [0, 1, 4, 7, 8])) == 2
    assert meaning.places([0, 1], [0, 1]) == []


def test_an_answer_needs_a_cut_line_as_proof():
    [place] = meaning.places(list(range(7)), [0, 1, 4, 5, 6])
    found = meaning.read_answer("Sure! " + answer(4), place)
    assert found["line"] == 3 and found["rule"] == "condition"
    for raw in (
        answer(2),
        answer(0),
        answer(99),
        answer(4, changed=False),
        answer(4, rule="none"),
        answer(True),
        answer("4"),
    ):
        assert meaning.read_answer(raw, place) is None
    for raw in ("", "no", "{}", "[1]"):
        with pytest.raises(LLMError):
            meaning.read_answer(raw, place)


def test_the_button_keeps_the_missing_sentence(monkeypatch):
    monkeypatch.setattr(meaning, "chat", lambda *args, **kwargs: answer(4))
    proposal = cut(2, 5)
    meaning.check(TIMELINE, LINES, proposal, MODEL)
    [change] = proposal["changes"]
    [finding] = change["meaning"]
    assert (finding["line"], finding["start"], finding["end"]) == (3, 2, 0)
    assert proposal["meaning"] == {"model": "small", "checked": 1, "note": ""}
    move_edges(TIMELINE, LINES, proposal, 1, finding["start"], finding["end"])
    assert change["removed"] == [4, 5] and "meaning" not in change


def test_a_clip_can_get_longer_to_keep_a_sentence(monkeypatch):
    asked = []

    def reply(rules, text, **options):
        asked.append(text)
        number = next((n for n, row in enumerate(text.splitlines(), 1) if "CUT But only" in row), 0)
        return answer(number, changed=bool(number))

    monkeypatch.setattr(meaning, "chat", reply)
    proposal = make_clip_proposal(TIMELINE, 0, LINES, [(0, 3.9), (10, 13.9)], "Clip")
    meaning.check(TIMELINE, LINES, proposal, MODEL)
    assert len(asked) == 1
    first, second = proposal["changes"]
    assert (first["meaning"][0]["start"], first["meaning"][0]["end"]) == (0, 2)
    assert "meaning" not in second
    move_edges(TIMELINE, LINES, proposal, 1, 0, 2)
    assert first["added"] == [0, 1, 2, 3]


def test_a_failure_does_not_stop_the_suggestion(monkeypatch):
    def fail(*args, **kwargs):
        raise LLMError("The AI service rate limit was reached.")

    monkeypatch.setattr(meaning, "chat", fail)
    proposal = cut(2, 5)
    meaning.check(TIMELINE, LINES, proposal, MODEL)
    assert proposal["changes"][0]["accepted"] and "rate limit" in proposal["meaning"]["note"]


def test_the_check_is_off_until_a_model_is_chosen(monkeypatch):
    monkeypatch.delenv("MEANING_MODEL", raising=False)
    assert meaning.service() is None
    monkeypatch.setenv("MEANING_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setenv("MEANING_API_KEY", "k")
    monkeypatch.delenv("MEANING_BASE_URL", raising=False)
    assert meaning.service() == Service(
        "https://api.groq.com/openai/v1", "k", "openai/gpt-oss-120b"
    )


def test_another_service_needs_https_and_a_key():
    with pytest.raises(LLMError, match="https"):
        chat("a", "b", service=Service("http://example.com/v1", "k", "m"))
    with pytest.raises(LLMError, match="key"):
        chat("a", "b", service=Service("https://example.com/v1", "", "m"))


def test_groq_qwen_hides_its_thoughts():
    from core.llm import _service_options

    groq = Service("https://api.groq.com/openai/v1", "k", "qwen/qwen3.8-27b")
    assert _service_options(groq.model, groq, "medium") == {
        "reasoning_effort": "medium",
        "extra_body": {"reasoning_format": "hidden"},
    }
    assert _service_options("qwen3.5:4b", MODEL, "medium") == {"reasoning_effort": "none"}
    # gpt-oss does not know this option.
    assert _service_options("openai/gpt-oss-120b", groq, "medium") == {"reasoning_effort": "medium"}


def test_the_check_uses_its_own_model(fake_openai, monkeypatch):
    address = f"http://127.0.0.1:{fake_openai._server.server_port}/v1"
    fake_openai.replies["other"] = answer(4)
    raw = chat("rules", "text", service=Service(address, "", "other"), local_limit=300)
    assert json.loads(raw)["lost_line"] == 4
    [request] = fake_openai.requests
    assert request["model"] == "other" and request["max_tokens"] == 300
