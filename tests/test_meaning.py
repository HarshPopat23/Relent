"""Does a cut change what the speaker said?"""

import json
from fractions import Fraction
from pathlib import Path

import pytest

from core import meaning
from core.llm import LLMError, Service, chat
from core.review import (
    make_clip_proposal,
    make_proposal,
    mark_leftovers,
    move_edges,
    warnings,
)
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


def test_the_word_checks_on_real_speech():
    def found(*texts, cut):
        lines = [{"text": text} for text in texts]
        old = list(range(len(lines)))
        return warnings(old, [n for n in old if n != cut], lines)

    # These two were missed in real videos.
    assert found("Hide it.", "And this is, I'm not saying all the time, but often.", "Yes.", cut=1)
    question = "What is your favourite line in the film?"
    [text] = found(question, "Pity the living.", "I will get through.", cut=1)
    assert "lost its answer" in text
    # And these were wrong warnings.
    assert not found("It helps.", "But.", "We go on.", cut=1)
    assert not found("It helps.", "But you want to explain it.", "We go on.", cut=1)
    assert not found("It helps.", "It is a natural thing to think about.", "We go on.", cut=1)
    assert not found("It is easy, right?", "Yes, it is.", "We go on.", cut=1)
    assert not found("It was empty.", "I was sad.", "But I remember the end.", cut=1)


def edit_of(*kept, count=100, lines=None):
    """An edit that keeps these lines, in this order. Every line is 2 seconds long."""
    lines = lines or make_lines(*[f"Line {n}." for n in range(count)])
    clips = [{"id": n, "in": line * 50, "out": line * 50 + 50} for n, line in enumerate(kept)]
    timeline = {**new_timeline(Fraction(25), len(lines) * 2), "clips": clips}
    return meaning.Edit(timeline, lines)


def test_each_cut_is_shown_with_the_lines_around_it():
    edit = edit_of(0, 1, 4, 5, 6, lines=LINES)
    [place] = meaning.places(edit)
    assert meaning.listing(place, edit).splitlines()[:4] == [
        "1 KEPT Welcome back.",
        "2 KEPT You should quit your job.",
        "3 CUT It is a big step.",
        "4 CUT But only with two years of savings.",
    ]
    words = meaning.listing(place, edit, marks=False, only_kept=True)
    assert words.splitlines()[1:3] == ["You should quit your job.", "My sister did it."]

    def cut(*kept, count):
        return [
            [line for line, kept_ in place if not kept_]
            for place in meaning.places(edit_of(*kept, count=count))
        ]

    # A long cut is shown at both ends, and only next to a kept line.
    assert cut(*range(20), *range(80, 100), count=100) == [[*range(20, 30), -1, *range(70, 80)]]
    assert cut(*range(40, 50), count=50) == [[-1, *range(30, 40)]]
    assert cut(*range(10), count=50) == [[*range(10, 20), -1]]
    for length in (1, 9, 10, 11, 19, 20):
        assert cut(*range(5), *range(5 + length, 40), count=40) == [[*range(5, 5 + length)]]
    # Two cuts are two questions, and nothing is asked without a cut.
    assert cut(0, 1, 4, 7, 8, count=9) == [[2, 3], [5, 6]]
    assert cut(*range(9), count=9) == []


def test_moved_parts_are_checked_where_they_are_heard_now():
    # Line 3 is cut. Lines 4 to 6 were moved to the start.
    places = meaning.places(edit_of(4, 5, 6, 0, 1, 2, count=8))
    assert places[0] == [(3, False), (4, True), (5, True), (6, True)]
    assert [line for line, kept in places[1] if not kept] == [7]
    assert places[-1][-1] == (3, False)
    assert all(line in range(8) for place in places for line, _ in place)


def test_a_trim_in_the_middle_of_a_sentence_is_a_cut_too():
    words = ["I", "would", "do", "it", "again", "but", "never", "alone."]
    line = {"start": 0.0, "end": 4.0, "text": " ".join(words)}
    line["words"] = [[n * 0.5, n * 0.5 + 0.4, word] for n, word in enumerate(words)]
    timeline = {**new_timeline(Fraction(25), 4), "clips": [{"id": 1, "in": 0, "out": 62}]}
    edit = meaning.Edit(timeline, [line])
    [place] = meaning.places(edit)
    assert meaning.listing(place, edit).splitlines() == [
        "1 KEPT I would do it again",
        "2 CUT but never alone.",
    ]
    # A cut "um" is not a question for the model.
    line["words"][5][2] = "um"
    timeline["clips"] = [{"id": 1, "in": 0, "out": 62}, {"id": 2, "in": 75, "out": 100}]
    assert meaning.places(meaning.Edit(timeline, [line])) == []


def test_a_correction_that_comes_much_later_is_compared_with_its_claim():
    texts = [f"This is sentence number {n}." for n in range(80)]
    texts[10] = "The new battery is completely waterproof."
    texts[60] = "Earlier I said the battery is waterproof, that is not true."
    edit = edit_of(*range(5, 20), lines=make_lines(*texts))
    far = [place for place in meaning.places(edit) if (60, False) in place]
    assert len(far) == 1 and (10, True) in far[0] and (-1, False) in far[0]
    # When the correction is heard, or the claim is cut, there is nothing to ask.
    for kept in ([*range(5, 20), 60], range(12, 20)):
        edit = edit_of(*kept, lines=make_lines(*texts))
        assert not any((60, False) in place for place in meaning.places(edit))


def test_the_model_sees_who_speaks():
    lines = [
        {**line, "speaker": who} for line, who in zip(LINES, (0, 1, 1, None, 1, 0, 0), strict=True)
    ]
    edit = edit_of(0, 1, 4, 5, 6, lines=lines)
    rows = meaning.listing(meaning.places(edit)[0], edit).splitlines()
    assert rows[1] == "2 KEPT Speaker 2: You should quit your job."
    assert rows[3] == "4 CUT But only with two years of savings."
    # With one speaker the name says nothing.
    alone = edit_of(0, 1, 4, 5, 6, lines=[{**line, "speaker": 0} for line in LINES])
    assert "Speaker" not in meaning.listing(meaning.places(alone)[0], alone)


class FakeModel:
    """Finds the sentence about savings when it was cut. Counts the questions of each kind."""

    def __init__(self, meant=False):
        self.asked, self.meant, self.first, self.problem = [], meant, True, False
        self.models = []

    def __call__(self, system, text, **options):
        self.asked.append(system)
        self.models.append(options["service"].model)
        if not system:
            assert text.startswith("Document: ") and "\nClaim: Everybody should quit." in text
            return "Yes" if self.meant else "No"
        if system == meaning.HINT_PROMPT:
            belief = {"listener_believes": "Everybody should quit.", "problem": self.problem}
            return json.dumps(belief)
        if system == meaning.MEANT_PROMPT:
            return json.dumps({"agrees": self.meant})
        number = next((n for n, row in enumerate(text.splitlines(), 1) if "CUT But only" in row), 0)
        changed = self.first and bool(number) and "KEPT You should quit" in text
        return answer(number, changed=changed)


@pytest.fixture
def fake_model(monkeypatch):
    model = FakeModel()
    monkeypatch.setattr(meaning, "chat", model)
    return model


def test_an_answer_needs_a_cut_line_as_proof(monkeypatch):
    edit = edit_of(0, 1, 4, 5, 6, lines=LINES)
    [place] = meaning.places(edit)

    def judged(raw):
        monkeypatch.setattr(meaning, "chat", lambda *args, **kwargs: raw)
        return meaning.judge(place, edit, MODEL, "one")

    found = judged("Sure! " + answer(4))
    assert found["row"] == 4 and found["rule"] == "condition"
    for raw in (
        answer(2),
        answer(0),
        answer(99),
        answer(4, changed=False),
        answer(4, rule="none"),
        answer(True),
        answer("4"),
    ):
        assert judged(raw) is None
    for raw in ("", "no", "{}", "[1]"):
        with pytest.raises(LLMError):
            judged(raw)


def test_a_warning_must_not_be_what_the_speaker_means(fake_model, monkeypatch):
    edit = edit_of(0, 1, 4, 5, 6, lines=LINES)
    [place] = meaning.places(edit)
    log = []
    assert meaning.judge(place, edit, MODEL, "confirm", log)["row"] == 4
    assert len(fake_model.asked) == len(log) == 2
    # A saved first answer needs only the last question.
    assert meaning.judge(place, edit, MODEL, "confirm", first=log[0])["row"] == 4
    assert len(fake_model.asked) == 3
    fake_model.meant = True
    assert meaning.judge(place, edit, MODEL, "confirm") is None
    # The same sentence twice is not a change.
    fake_model.meant = False
    same = {**log[0], "speaker_meant": "everybody should quit"}
    assert meaning.judge(place, edit, MODEL, "confirm", first=same) is None


@pytest.mark.parametrize("name", ["other:9b", "bespoke-minicheck"])
def test_another_model_can_answer_the_last_question(fake_model, monkeypatch, name):
    monkeypatch.setenv("MEANING_SECOND_MODEL", name)
    edit = edit_of(0, 1, 4, 5, 6, lines=LINES)
    [place] = meaning.places(edit)
    assert meaning.judge(place, edit, MODEL, "confirm")["row"] == 4
    assert fake_model.models == ["small", name]
    fake_model.meant = True
    assert meaning.judge(place, edit, MODEL, "confirm") is None


def test_the_guided_way_asks_about_the_risky_line(fake_model):
    edit = edit_of(0, 1, 4, 5, 6, lines=LINES)
    [place] = meaning.places(edit)
    fake_model.first = False
    assert meaning.judge(place, edit, MODEL, "guided") is None
    fake_model.problem = True
    log = []
    found = meaning.judge(place, edit, MODEL, "guided", log)
    assert (found["row"], found["rule"]) == (4, "condition") and len(log) == 3
    fake_model.meant = True
    assert meaning.judge(place, edit, MODEL, "guided") is None


@pytest.mark.parametrize(
    ("texts", "cut", "rule"),
    [
        (["We won.", "Do you regret it?", "Every single day."], 1, "question"),
        (["Is it hard?", "It is easy.", "My brother is a cook."], 1, "question"),
        (["It never helps.", "Is planning better?", "Yes, absolutely."], 1, "question"),
        (["He is a cook.", "My boss always says this.", "Nobody needs a break."], 1, "quote"),
        (["Some are born better.", "But it has to match the job.", "Next one."], 1, "condition"),
        (["Tom is a cook.", "Then there was Ben.", "He stole a car."], 1, "who"),
        (["We opened a shop.", "The street was quiet.", "Now we have five shops."], 1, None),
    ],
)
def test_the_questions_fit_the_cut(texts, cut, rule):
    lines = make_lines(*texts)
    edit = edit_of(*[n for n in range(len(texts)) if n != cut], lines=lines)
    [place] = meaning.places(edit)
    asked = meaning.hints(place, edit)
    assert (rule in [item[1] for item in asked]) if rule else not asked
    assert all(place[item[0] - 1] == (cut, False) for item in asked)


def test_the_claims_way_reads_the_edit_first(monkeypatch):
    edit = edit_of(0, 1, 4, 5, 6, lines=LINES)
    [place] = meaning.places(edit)
    seen = []

    def reply(system, text, **options):
        seen.append(text)
        if system == meaning.CLAIMS_PROMPT:
            return json.dumps({"claims": ["You should quit.", "Her sister quit."]})
        result = {"claim": 1, "speaker_means_it": False, "lost_line": 4, "rule": "condition"}
        return json.dumps({"results": [{**result, "lost_line": 2}, "x", result]})

    monkeypatch.setattr(meaning, "chat", reply)
    found = meaning.judge(place, edit, MODEL, "claims")
    assert found["row"] == 4 and found["believes"] == "You should quit."
    assert "savings" not in seen[0] and "4 CUT But only" in seen[1] and "2 Her sister" in seen[1]


def test_the_button_keeps_the_missing_sentence(fake_model):
    proposal, known = cut(2, 5), {}
    meaning.check(TIMELINE, LINES, proposal, MODEL, known)
    [change] = proposal["changes"]
    [finding] = change["meaning"]
    assert (finding["line"], finding["start"], finding["end"]) == (3, 2, 0)
    assert proposal["meaning"] == {"model": "small", "checked": 1, "waiting": 0, "note": ""}
    move_edges(TIMELINE, LINES, proposal, 1, finding["start"], finding["end"])
    assert change["removed"] == [4, 5]
    # The edge moved, so this place is new. Without a question it waits, and it says so.
    meaning.check(TIMELINE, LINES, proposal, MODEL, known, ask=0)
    assert "meaning" not in change and proposal["meaning"]["waiting"] == 1
    meaning.check(TIMELINE, LINES, proposal, MODEL, known)
    assert "meaning" not in change and proposal["meaning"]["checked"] == 1
    # Moving back needs no new question.
    questions = len(fake_model.asked)
    move_edges(TIMELINE, LINES, proposal, 1, -2, 0)
    meaning.check(TIMELINE, LINES, proposal, MODEL, known, ask=0)
    assert change["meaning"][0]["line"] == 3 and len(fake_model.asked) == questions


def test_a_clip_can_get_longer_to_keep_a_sentence(fake_model):
    proposal, known = make_clip_proposal(TIMELINE, 0, LINES, [(0, 3.9), (10, 13.9)], "Clip"), {}
    meaning.check(TIMELINE, LINES, proposal, MODEL, known)
    assert proposal["meaning"]["checked"] == 1
    first, second = proposal["changes"]
    assert (first["meaning"][0]["start"], first["meaning"][0]["end"]) == (0, 2)
    assert "meaning" not in second
    # Without the first passage, nobody hears the advice, so there is nothing to warn about.
    first["accepted"] = False
    meaning.check(TIMELINE, LINES, proposal, MODEL, known)
    assert not any("meaning" in change for change in proposal["changes"])
    first["accepted"] = True
    move_edges(TIMELINE, LINES, proposal, 1, 0, 2)
    assert first["added"] == [0, 1, 2, 3]


def test_an_edit_by_hand_is_checked_and_old_answers_are_used_again(fake_model):
    timeline, known = {**TIMELINE, "clips": [{"id": 1, "in": 0, "out": 97}]}, {}
    state = meaning.check_edit(timeline, LINES, MODEL, known)
    assert (state["checked"], state["waiting"], state["found"]) == (0, 1, [])
    state = meaning.check_edit(timeline, LINES, MODEL, known, ask=9)
    [found] = state["found"]
    assert found["line"] == 3 and found["believes"] == "Everybody should quit."
    questions = len(fake_model.asked)
    assert meaning.check_edit(timeline, LINES, MODEL, known)["found"] == [found]
    assert len(fake_model.asked) == questions
    # Another model has to answer for itself.
    other = MODEL._replace(model="other")
    assert meaning.check_edit(timeline, LINES, other, known)["waiting"] == 1


def test_the_rest_of_a_sentence_after_a_cut_is_shown():
    lines = make_lines(
        "It is dead.",
        "You should have a box where you hide your phone.",
        "Out of sight, out of mind.",
        "And this is, listen, I'm not saying all the time.",
        "I run a business.",
        "People seem less trustworthy, less",
        "intelligent, all of these things.",
        "Thank you.",
    )
    timeline = new_timeline(Fraction(25), 16)

    def suggest(first, last):
        op = {"type": "remove", "in": first * 50, "out": last * 50 + 47}
        label = f"Cut lines {first + 1} to {last + 1}"
        return make_proposal(timeline, 0, lines, [{"op": op, "label": label}], "x")

    proposal = suggest(1, 2)
    [item] = proposal["changes"][0]["leftovers"]
    assert (item["line"], item["why"], item["start"], item["end"]) == (3, "goes on", 0, 1)
    move_edges(timeline, lines, proposal, 1, 0, 1)
    mark_leftovers(timeline, lines, proposal)
    assert proposal["changes"][0]["leftovers"] == []
    [half] = suggest(4, 5)["changes"][0]["leftovers"]
    assert (half["line"], half["why"]) == (6, "half")
    [end] = suggest(6, 7)["changes"][0]["leftovers"]
    assert (end["line"], end["why"], end["start"]) == (5, "no end", -1)
    clip = make_clip_proposal(timeline, 0, lines, [(6, 9.9)], "Clip")
    assert clip["changes"][0]["leftovers"][0]["start"] == -1


def test_a_failure_does_not_stop_the_suggestion(monkeypatch):
    def fail(*args, **kwargs):
        raise LLMError("The AI service rate limit was reached.")

    monkeypatch.setattr(meaning, "chat", fail)
    proposal = cut(2, 5)
    meaning.check(TIMELINE, LINES, proposal, MODEL)
    assert proposal["changes"][0]["accepted"] and "rate limit" in proposal["meaning"]["note"]
    assert proposal["meaning"]["waiting"] == 1 and proposal["meaning"]["checked"] == 0


def test_the_check_is_off_until_a_model_is_chosen(monkeypatch):
    monkeypatch.delenv("MEANING_MODEL", raising=False)
    assert meaning.service() is None
    monkeypatch.setenv("MEANING_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setenv("MEANING_API_KEY", "k")
    monkeypatch.delenv("MEANING_BASE_URL", raising=False)
    assert meaning.service() == Service("http://localhost:11434/v1", "k", "openai/gpt-oss-120b")
    monkeypatch.setenv("MEANING_THINK", "true")
    assert meaning.service().think
    monkeypatch.setenv("MEANING_MODE", "nonsense")
    assert meaning.mode() == "confirm"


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
    thinks = MODEL._replace(think=True)
    assert _service_options("qwen3.5:4b", thinks, "medium") == {"reasoning_effort": "medium"}
    # Granite 4.2 also thinks first, so without this it used its whole limit on thoughts.
    assert _service_options("granite4.2:3b", MODEL, "medium") == {"reasoning_effort": "none"}
    # gpt-oss does not know this option.
    assert _service_options("openai/gpt-oss-120b", groq, "medium") == {"reasoning_effort": "medium"}


def test_the_check_uses_its_own_model(fake_openai, monkeypatch):
    address = f"http://127.0.0.1:{fake_openai._server.server_port}/v1"
    fake_openai.replies["other"] = answer(4)
    raw = chat("rules", "text", service=Service(address, "", "other"), local_limit=300)
    assert json.loads(raw)["lost_line"] == 4
    [request] = fake_openai.requests
    assert request["model"] == "other" and request["max_tokens"] == 300


def test_a_phrase_that_looks_like_a_question_needs_no_answer():
    from core.review import is_question

    assert not is_question("You know what?") and not is_question("And guess what?")
    assert is_question("Do you know what a tide is?")
