"""The examples for training a small model, and the tools around it."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "training")]

import add_model
import add_videos
import clean_model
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
    good |= {"repaired": False, "edit": 1, "undone": False}
    for change in (
        {},
        {"applied": False},
        {"undone": True},
        {"picked": 0, "lines": [2, 3, 4]},
        {"versions": chat},
        {"repaired": True},
        {"lines": [8, 9, 12]},
        {"picked": 0, "lines": [1, 2, 3, 4], "moved": True},
    ):
        store.save_choice(name, "30 second clip about it", good | change)
    # Saved by an older version: nobody knows if the user took it back.
    store.save_choice(name, "old", {key: value for key, value in good.items() if key != "undone"})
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
    assert found == [{"request": "the </script> story", "first": 3, "last": 8, "seconds": 30}]
    made = label_clips.case("1", project("a", lines), found[0])
    assert made["lines"][0][0] == 1 and made["lines"][-1][0] == 8 + label_clips.AROUND
    assert "the </script> story" not in label_clips.page([made], "x")
    assert made["seconds"] == 30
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
    monkeypatch.setattr(finder, "SECOND_READING", True)
    monkeypatch.setattr(finder, "READ_MODEL", "")
    monkeypatch.setattr(finder, "read_again", lambda *_: finder.Reading((9, 14)))
    answers = {versions_test.key(test): versions_test.answer(lines, "a, 30 seconds", "", [])}
    said = answers[versions_test.key(test)]
    assert said["versions"] == [[10, 15, True]] and said["sure"] is False
    monkeypatch.setattr(finder, "read_again", lambda *_: finder.Reading(None))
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
    assert "python train.py --try" in text and "pip install -q unsloth" in text


def test_the_model_gets_a_number_of_ideas_that_fits_the_video(monkeypatch):
    asked = []

    def chat(_, user, **options):
        asked.append(user)
        return '{"clips": []}'

    monkeypatch.setattr(label_clips, "chat", chat)
    lines = video(2, 200)
    label_clips.suggest(lines, 0, 40, "")
    label_clips.suggest(lines, 0, 200, "", 30)
    label_clips.suggest(lines, 0, 200, "", 60)
    assert "Think of 3 different short clips of about 30 seconds" in asked[0]
    assert "Think of 8 different" in asked[1]
    assert "Think of 4 different short clips of about 60 seconds" in asked[2]


def test_the_page_for_the_test_shows_no_guess():
    lines = video(2)
    lines[4]["text"] = "I love my guitar and __ABSENT__ </script>."
    guess = {"request": "the river", "first": 3, "last": 8, "seconds": 60}
    made = label_clips.case("1", project("a", lines), guess)
    nothing = label_clips.absent("a", lines)
    assert len(nothing) == 2 and not any("guitar" in item["request"] for item in nothing)
    assert all("first" not in item and item["group"] == "not there" for item in nothing)
    html = label_clips.test_page([made], nothing, "x")
    cases = html.split("const cases=")[1].split(",absent=")[0]
    assert '"first"' not in cases and '"last"' not in cases and '"seconds": 60' in cases
    assert html.count("</script>") == 1 and "tests.json" in html and "labels_train" not in html
    assert "every" in html and "first guess" not in html


@pytest.fixture
def relent(tmp_path, monkeypatch):
    """An empty Relent, and a folder with two videos."""
    data = tmp_path / "data"
    monkeypatch.setattr(make_training, "TEST_VIDEOS", data / "test_videos.json")
    monkeypatch.setattr(make_training, "DATABASE", data / "relent.db")
    monkeypatch.setattr(add_videos, "DATABASE", data / "relent.db")
    monkeypatch.setattr(add_videos, "test_texts", lambda: make_training.test_texts(tmp_path))
    store = Store(data / "relent.db")
    folder = tmp_path / "videos"
    folder.mkdir()
    for number, name in enumerate(("a.mp4", "b.MKV")):
        (folder / name).write_bytes(bytes([number]) * 100)
    (folder / "notes.txt").write_text("no video")
    done = []

    def handlers(where, _):
        def process(job, report):
            report("Transcribing speech", 0.3)
            path = Path(job["payload"]["source"])
            done.append(path.name)
            if path.name == "bad.mp4":
                raise RuntimeError("no sound")
            result = {"segments": video(len(done), 60)}
            return {"project_id": where.create_project(path.stem, str(path), result, None)}

        return {"process": process}

    monkeypatch.setattr(add_videos.server, "_make_handlers", handlers)

    def add(kind, where=folder):
        monkeypatch.setattr(sys, "argv", ["add_videos.py", kind, str(where)])
        add_videos.main()

    return add, store, folder, done


def test_a_folder_of_videos_is_added_only_once(relent, capsys):
    add, store, folder, done = relent
    add("train")
    add("train")
    assert done == ["a.mp4", "b.MKV"] and len(store.projects()) == 2
    assert "2 of 2 videos are ready for: train" in capsys.readouterr().out
    assert make_training.saved_test_videos() == []
    # One bad file does not stop the others, but the script says it.
    (folder / "bad.mp4").write_bytes(b"x")
    with pytest.raises(SystemExit):
        add("train")
    out = capsys.readouterr().out
    assert "ERROR RuntimeError: no sound" in out and "2 of 3 videos are ready" in out


def test_videos_for_the_test_never_train(relent, tmp_path, capsys):
    add, store, folder, done = relent
    other = tmp_path / "test"
    other.mkdir()
    (other / "copy.mp4").write_bytes((folder / "a.mp4").read_bytes())
    add("test", other)
    name = store.projects()[0]["id"]
    assert make_training.saved_test_videos() == [name]
    # The same file is also in the other folder, with another name.
    add("train")
    assert done == ["copy.mp4", "b.MKV"] and "left out" in capsys.readouterr().out
    texts = make_training.test_texts(tmp_path)
    lines = store.project(name)["result"]["segments"]
    assert list(texts) == [name] and make_training.is_test_video(name, lines, texts)


def gguf(path: Path, extra: int = 1) -> dict[bytes, bytes]:
    """A small file with 3 blocks. The last "extra" ones only help to guess ahead."""
    pack = clean_model.struct.pack

    def text(words: bytes) -> bytes:
        return pack("<Q", len(words)) + words

    facts = [
        text(b"general.architecture") + pack("<I", 8) + text(b"qwen35"),
        text(b"qwen35.block_count") + pack("<II", 4, 3),
        text(b"names") + pack("<IIQ", 9, 8, 2) + text(b"a") + text(b"bc"),
        text(b"qwen35.attention.recurrent_layers") + pack("<IIQ", 9, 7, 3) + bytes([1, 0, 1]),
    ]
    if extra:
        facts.append(text(b"qwen35.nextn_predict_layers") + pack("<II", 4, extra))
    names = [b"token_embd.weight", b"blk.0.a", b"blk.2.nextn.b", b"blk.1.a"]
    data = {name: bytes([65 + n]) * (10 + 30 * n) for n, name in enumerate(names)}
    table, body = b"", b""
    for name, content in data.items():
        table += text(name) + pack("<IQIQ", 1, len(content), 24, len(body))
        body += content + bytes(-len(content) % 32)
    head = b"GGUF" + pack("<IQQ", 3, len(names), len(facts)) + b"".join(facts) + table
    path.write_bytes(head + bytes(-len(head) % 32) + body)
    return data


def test_the_unused_block_is_taken_out_and_the_rest_stays(tmp_path):
    old, new = tmp_path / "old.gguf", tmp_path / "new.gguf"
    data = gguf(old)
    assert clean_model.clean(old, new) == 1
    made = new.read_bytes()
    assert b"nextn" not in made and made.count(b"C" * 70) == 0
    for name in (b"token_embd.weight", b"blk.0.a", b"blk.1.a"):
        place = made.index(clean_model._packed(name)) + 8 + len(name) + 4 + 8 + 4
        offset = clean_model.struct.unpack("<Q", made[place : place + 8])[0]
        begin = len(made) - sum((len(data[n]) + 31) // 32 * 32 for n in data if b"nextn" not in n)
        assert made[begin + offset :].startswith(data[name])
    # Now there is nothing more to do, and half a file is not accepted.
    assert clean_model.clean(new, tmp_path / "again.gguf") == 0
    assert not (tmp_path / "again.gguf").exists()
    (tmp_path / "half.gguf").write_bytes(old.read_bytes()[:-150])
    with pytest.raises(SystemExit):
        clean_model.clean(tmp_path / "half.gguf", new)


def test_a_model_that_does_not_load_is_cleaned_and_tried_again(tmp_path, monkeypatch, capsys):
    model = tmp_path / "relent.gguf"
    gguf(model)
    made = []

    def ollama(*words):
        if words[0] == "create":
            made.append((tmp_path / "Modelfile").read_text().splitlines()[0])
            if len(made) == 1:
                raise SystemExit("ollama create failed")
        return "FROM x\nPARAMETER top_k 20\n"

    monkeypatch.setattr(add_model, "ollama", ollama)
    monkeypatch.setattr(add_model, "chat", lambda *_, **__: '{"first": 2, "last": 6}')
    monkeypatch.setattr(sys, "argv", ["add_model.py", str(model), "mine"])
    add_model.main()
    assert "relent.gguf" in made[0] and "relent-clean.gguf" in made[1]
    assert 'mine says: {"first": 2' in capsys.readouterr().out


def test_the_training_goes_on_from_the_last_complete_save(tmp_path):
    def save(number: int, **files):
        folder = tmp_path / f"checkpoint-{number}"
        folder.mkdir()
        parts = {"trainer_state.json": "{}", "optimizer.pt": "x", "scheduler.pt": "x"}
        parts |= {"adapter_model.safetensors": "x"} | files
        for name, content in parts.items():
            (folder / name).write_text(content)
        return str(folder)

    assert train.last_save(tmp_path) is None
    good = save(80)
    save(100, **{"trainer_state.json": '{"half'})
    save(120, **{"adapter_model.safetensors": ""})
    assert train.last_save(tmp_path) == good


def test_a_folder_keeps_the_progress_of_one_training_only(tmp_path):
    asked = train.argparse.Namespace(data=tmp_path, model="m", epochs=3, trial=False)
    for name in ("train.jsonl", "val.jsonl"):
        (tmp_path / name).write_text("one")
    train.same_training(tmp_path, asked)
    train.same_training(tmp_path, asked)
    (tmp_path / "train.jsonl").write_text("two")
    with pytest.raises(SystemExit):
        train.same_training(tmp_path, asked)


def test_old_readings_are_used_again(monkeypatch):
    lines = video(4)
    monkeypatch.setattr(edges, "EDGE_MODE", "off")
    monkeypatch.setattr(finder, "read_again", None)
    monkeypatch.setattr(finder, "READ_MODEL", "big")
    old = {"readings": [[10, 15, True], [11, 16, True]]}
    said = versions_test.answer(lines, "a, 30 seconds", "", [29, 30, 31, 32, 33, 34], old)
    assert said["moved"] and said["versions"][0] == [10, 15, True] and said["sure"] is False
    assert said["one"]["moved"] and finder.ONE_READING is False and len(said["took"]) == 1
    test = {"project": "p", "request": "a, 30 seconds", "first": 10, "last": 15, "learned": False}
    test |= {"starts": [10], "ends": [15]}
    text = versions_test.score([test], {versions_test.key(test): said}, {"p": lines})
    assert text.count("version 1: 1 of 1 (100%), new") == 2 and "only one second reading" in text
    assert text.count("moved by the readings: 1 of 1") == 2
