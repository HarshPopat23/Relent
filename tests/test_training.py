"""The examples for training a small model, and the tools around it."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "training")]

import add_model
import label_clips
import make_training
import train
import versions_test

from core import edges, finder
from core.projects import Store

WORDS = ["garden", "river", "music", "winter", "bridge", "letter", "engine", "island"]


def video(seed: int, count: int = 40) -> list[dict]:
    return [
        {
            "start": n * 5.0,
            "end": n * 5.0 + 4.9,
            "text": f"The {WORDS[(n + seed) % 8]} of story {seed} has part {n} with the "
            f"{WORDS[(n * 3 + seed) % 8]} in it.",
        }
        for n in range(count)
    ]


def project(name: str, lines: list[dict]) -> dict:
    return {"id": name, "name": f"Video {name}", "result": {"segments": lines}}


def clip(name: str, first: int = 10, last: int = 15, **more) -> dict:
    wish = {"request": "the river story, 30 seconds", "first": first, "last": last}
    return {"project": name, "source": "page", **wish, **more}


def test_examples_ask_exactly_what_the_app_asks(monkeypatch):
    lines = video(1)
    made, why = make_training.questions(lines, clip("a"), "Video a")
    assert not why and len(made) == make_training.VARIANTS
    # The clip is the same every time, but the lines around it are not.
    assert len({example["messages"][1]["content"] for example in made}) == len(made)
    for example in made:
        assert json.loads(example["messages"][2]["content"]) == {"first": 10, "last": 15}
        assert "[10] " in example["messages"][1]["content"]
    asked = []

    def chat(system, user, **_):
        asked.append((system, user))
        return '{"first": 10, "last": 15}'

    monkeypatch.setattr(edges, "chat", chat)
    choice = edges.Choice(lines, list(range(9, 15)), "the river story, 30 seconds", 30)
    said = edges.ask(choice, "Video a", mode="trained")
    assert said == {"first": 9, "last": 14}
    assert list(asked[0]) == [message["content"] for message in made[0]["messages"][:2]]


def test_test_videos_and_bad_clips_stay_out():
    lines = {name: video(n) for n, name in enumerate("abcd")}
    projects = {name: project(name, text) for name, text in lines.items()}
    # The same test video under another name.
    projects["copy"] = project("copy", lines["d"])
    tests = {"d": make_training.sentences(lines["d"])}
    clips = [clip(name) for name in ("a", "b", "c", "d", "copy", "gone")]
    clips += [clip("a"), clip("a", last=30), clip("b", first=39, last=60)]
    learn, check, report = make_training.build(clips, projects, tests)
    videos = {example["video"] for example in learn}
    assert videos | {example["video"] for example in check} == set("abc")
    # A video is for learning or for checking, and never for both.
    assert not videos & {example["video"] for example in check} and len(check) == 1
    for line in ("good clips: 3 from 3", "a test video: 2", "gone: 1", "too long or too short"):
        assert line in report


def test_only_real_choices_of_the_user_are_used(tmp_path):
    store = Store(tmp_path / "relent.db")
    name = store.create_project("Talk", None, {}, None)
    ours = [{"first": 2, "last": 4, "by": "search"}, {"first": 8, "last": 9, "by": "reading"}]
    chat = [{**version, "by": "chat"} for version in ours]
    good = {"applied": True, "versions": ours, "picked": 1, "lines": [8, 9], "moved": False}
    good["repaired"] = False
    for change in (
        {},
        {"applied": False},
        {"picked": 0, "lines": [2, 3, 4]},
        {"versions": chat},
        {"repaired": True},
        {"lines": [8, 9, 12]},
        {"picked": 0, "lines": [1, 2, 3, 4], "moved": True},
    ):
        store.save_choice(name, "30 second clip about it", good | change)
    found = make_training.from_choices(store)
    assert [(item["first"], item["last"]) for item in found] == [(9, 10), (2, 5)]


def test_a_short_video_shows_where_a_person_cut():
    long = video(3, 80)
    short = [{**line, "start": line["start"] - 100, "end": line["end"] - 100} for line in long]
    one = project("short", short[20:27]) | {"name": "The river #shorts"}
    found = make_training.from_short_videos([one, project("long", long)])
    assert found == [
        {
            "project": "long",
            "request": "The river, 30 seconds",
            "first": 21,
            "last": 27,
            "source": "short video",
        }
    ]
    # Made from two places, or from another video.
    assert make_training.find_inside(short[5:9] + short[30:34], long) is None
    assert make_training.find_inside(video(9, 7), long) is None


def test_the_page_gets_ideas_from_the_model(monkeypatch):
    lines = video(2)
    ideas = [
        {"request": " the </script> story ", "first": 3, "last": 8},
        {"request": "outside", "first": 30, "last": 99},
        {"request": "", "first": 3, "last": 8},
    ]
    monkeypatch.setattr(label_clips, "chat", lambda *_, **__: json.dumps({"clips": ideas}))
    found = label_clips.suggest(lines, 0, 40, "")
    assert found == [{"request": "the </script> story", "first": 3, "last": 8}]
    made = label_clips.case("1", project("a", lines), found[0])
    assert made["lines"][0][0] == 1 and made["lines"][-1][0] == 8 + label_clips.AROUND
    assert "the </script> story" not in label_clips.page([made], "x")
    parts = label_clips.parts(lines, label_clips.tokens(label_clips.PROMPT) + 400)
    assert parts[0][0] == 0 and parts[-1][1] == 40 and len(parts) > 1
    assert all(a[1] == b[0] for a, b in zip(parts, parts[1:], strict=False))


class Letters:
    """A tokenizer with one number for every letter."""

    eos_token_id = 1

    def apply_chat_template(self, messages, **options):
        assert options == {
            "tokenize": False,
            "add_generation_prompt": True,
            "enable_thinking": False,
        }
        return "".join(message["content"] for message in messages) + "|"

    def __call__(self, text, **_):
        return {"input_ids": [ord(letter) for letter in text]}


def test_the_model_learns_only_the_answer(monkeypatch):
    messages = [{"content": "rules "}, {"content": "lines"}, {"content": '{"first": 1}'}]
    made = train.encode(Letters(), {"messages": messages})
    learned = [number for number in made["labels"] if number != train.IGNORE]
    assert learned == [*map(ord, '{"first": 1}'), 1]
    assert len(made["labels"]) == len(made["input_ids"])
    monkeypatch.setattr(train, "MAX_TOKENS", 10)
    assert train.encode(Letters(), {"messages": messages}) is None
    assert train.numbers('Sure: {"first": 3, "last": 9}') == (3, 9)
    assert train.numbers("no") is None and train.numbers('{"first": 3}') is None


def test_a_trained_model_gets_the_settings_of_its_base(tmp_path):
    base = (
        '# Modelfile generated by "ollama show"\n# FROM qwen3.5:4b\n\nFROM /blobs/sha256-1\n'
        "TEMPLATE {{ .Prompt }}\nRENDERER qwen3.5\nPARSER qwen3.5\nPARAMETER top_k 20\n"
        'LICENSE """\n   Apache License\nVersion 2.0\nFROM the licence\n"""\n'
    )
    text = add_model.modelfile(base, tmp_path / "a b.gguf")
    assert text.startswith('FROM "') and "a b.gguf" in text.splitlines()[0]
    assert text.count("FROM ") == 1 and "Apache" not in text and '"""' not in text
    for line in ("TEMPLATE {{ .Prompt }}", "RENDERER qwen3.5", "PARAMETER top_k 20"):
        assert line in text


def test_the_score_of_the_versions(monkeypatch):
    lines = video(4)
    test = {"project": "p", "request": "a, 30 seconds", "first": 10, "last": 15}
    test |= {"starts": [10], "ends": [15], "learned": False}
    absent = {"project": "p", "request": "b, 30 seconds"}
    monkeypatch.setattr(edges, "EDGE_MODE", "off")
    monkeypatch.setattr(finder, "second_readings", lambda *_: [finder.Reading((9, 14))])
    answers = {versions_test.key(test): versions_test.answer(lines, "a, 30 seconds", "", [])}
    said = answers[versions_test.key(test)]
    assert said["versions"] == [[10, 15, True]] and said["sure"] is False
    monkeypatch.setattr(finder, "second_readings", lambda *_: [finder.Reading(None)])
    nothing = versions_test.answer(lines, "b, 30 seconds", "", [])
    assert nothing["versions"] == [] and nothing["sure"] is None
    answers[versions_test.key(absent)] = nothing
    text = versions_test.score([test, absent], answers, {"p": lines})
    assert "version 1: 1 of 1 (100%)" in text and "no clip: 1 of 1, but called sure: 0" in text
    assert "please check: 1 of 1" in text and "another place or topic: 1 of 1" in text


@pytest.mark.parametrize("name", ["relent_training.ipynb"])
def test_the_notebook_uses_the_files_that_exist(name):
    book = json.loads((ROOT / "training" / name).read_text(encoding="utf-8"))
    text = "".join("".join(cell["source"]) for cell in book["cells"])
    assert "python train.py --try" in text and "pip install unsloth" in text
