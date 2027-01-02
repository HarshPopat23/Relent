"""Words that the speech model probably wrote wrong: finding them, and hearing them again."""

import shutil
import subprocess
import sys
import time
import wave

import pytest
from starlette.testclient import TestClient

import server
from core import wordcheck
from utils.ffmpeg import ffmpeg_path


def _lines(*texts, start=0.0):
    lines = []
    for text in texts:
        words = []
        for word in text.split():
            words.append([round(start, 2), round(start + 0.3, 2), word])
            start += 0.35
        lines.append({"start": words[0][0], "end": words[-1][1], "text": text, "words": words})
    return lines


TEXTS = (
    "What show is Reggie Dinkowsky and Tracy Morganen?",
    "How many of you have unbefriended someone on Facebook?",
)


def test_only_words_that_do_not_exist_are_strange():
    lines = _lines(*TEXTS, "We hadn't paid $5 for the 19th one-time well-known BMWs, John's or 24.")
    found = wordcheck.strange(lines, "Who is Reggie Dinkowsky? | WIRED")
    assert [(one["line"], one["word"], one["was"]) for one in found] == [
        (0, 7, "Morganen?"),
        (1, 5, "unbefriended"),
    ]
    # Without the title nobody knows this name. Only lines of the edit count.
    assert [one["was"] for one in wordcheck.strange(lines, "", [0])] == ["Dinkowsky", "Morganen?"]


def test_a_video_in_another_language_has_no_list():
    assert (
        wordcheck.strange(
            _lines(" ".join(f"xqzk{'abcdefghij'[n % 10] * (1 + n // 10)}w" for n in range(40)))
        )
        == []
    )


@pytest.mark.parametrize(
    ("again", "result"),
    [
        ("and Tracy Morgan in. Tracy plays", ("other", "Morgan in")),
        ("and Tracy Morgan? Tracy plays", ("other", "Morgan")),
        ("and Tracy Morganen. Tracy plays", ("same", None)),
        # Another word that does not exist, or that sounds like something else, is no help.
        ("and Tracy Morgynen? Tracy plays", ("unsure", None)),
        ("and Tracy banana? Tracy plays", ("unsure", None)),
        ("something else was heard here", ("unsure", None)),
        ("", ("unsure", None)),
    ],
)
def test_the_second_hearing_is_compared_word_by_word(again, result):
    words = ["and", "Tracy", "Morganen?", "Tracy", "plays"]
    assert wordcheck.compare(words, 2, again) == result


@pytest.fixture(scope="module")
def grey_video(tmp_path_factory):
    path = tmp_path_factory.mktemp("poster") / "grey.mp4"
    command = [ffmpeg_path(), "-v", "error", "-y", "-f", "lavfi", "-i"]
    command += ["color=0x404040:s=640x360:r=25:d=6", "-f", "lavfi", "-i", "sine=d=6"]
    subprocess.run([*command, "-shortest", str(path)], check=True)
    return str(path)


@pytest.fixture
def client(grey_video, tmp_path):
    app = server.create_app(data_dir=tmp_path / "data", vector_dir=tmp_path / "vector_db")
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        result = {"title": "Talk", "segments": _lines(*TEXTS)}
        result["transcript"] = " ".join(TEXTS)
        length = 150
        timeline = {"version": 1, "rate": "25/1", "length": length, "shape": "source"}
        timeline |= {"captions": True, "clips": [{"id": 1, "in": 0, "out": length}]}
        store = client.app.state.store
        client.url = f"/api/projects/{store.create_project('Talk', grey_video, result, timeline)}"
        yield client


def _job(client, body):
    answer = client.post(f"{client.url}/word-check", json=body)
    assert answer.status_code == 202, answer.text
    for _ in range(200):
        job = client.get(f"/api/jobs/{answer.json()['job_id']}").json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.05)
    raise AssertionError("The job did not end.")


def test_a_wrong_word_is_heard_again_and_corrected(client, monkeypatch):
    asked = []

    def hear(path, second):
        asked.append(second)
        heard = " ".join(TEXTS).replace("Morganen", "Morgan in")
        # Both places are in one piece of sound, so these words are heard twice.
        return f"{heard.replace('unbefriended', 'unfriended')} " * 2

    monkeypatch.setattr(wordcheck, "_hear", hear)
    monkeypatch.setattr(wordcheck, "_load_second", lambda: 0.0)
    monkeypatch.setattr(wordcheck, "_have_second_model", lambda: True)
    words = client.get(f"{client.url}/word-check").json()["words"]
    assert [word["was"] for word in words] == ["Dinkowsky", "Morganen?", "unbefriended"]
    job = _job(client, {"words": words[1:], "second": True})
    assert job["status"] == "done", job
    assert asked == [True]
    found = job["result"]["words"]
    assert [(word["result"], word["text"]) for word in found] == [
        ("other", "Morgan in?"),
        ("other", "unfriended"),
    ]
    changes = [{key: word[key] for key in ("line", "word", "was", "text")} for word in found]
    data = client.post(f"{client.url}/words", json={"changes": changes}).json()
    assert [line["text"] for line in data["segments"]] == [
        "What show is Reggie Dinkowsky and Tracy Morgan in?",
        "How many of you have unfriended someone on Facebook?",
    ]
    left = client.get(f"{client.url}/word-check").json()["words"]
    assert [word["was"] for word in left] == ["Dinkowsky"]
    # And back again.
    data = client.post(f"{client.url}/words", json={"changes": data["undo"]}).json()
    assert data["segments"][0]["text"] == TEXTS[0]


def test_a_model_that_cannot_be_loaded_says_so(client, monkeypatch):
    def fails(*_, **__):
        raise OSError("no internet")

    monkeypatch.setattr("onnx_asr.load_model", fails)
    monkeypatch.setattr(wordcheck, "_have_second_model", lambda: True)
    words = client.get(f"{client.url}/word-check").json()["words"]
    job = _job(client, {"words": words, "second": True})
    assert job["status"] == "failed"
    assert "about 1 GB" in job["error"]


def test_bad_requests_are_refused(client):
    url = f"{client.url}/word-check"
    assert client.post(url, content=b"no").status_code == 400
    assert client.post(url, json={"words": [{"line": 0}]}).status_code == 400
    old = {"line": 0, "word": 0, "was": "What"}
    assert client.post(url, json={"words": [old]}).status_code == 409


def test_right_words_are_not_in_the_list():
    words = (
        "can't Obama Atlantic pushback NPR Sacramento matin\u00e9e matinee O'Connell's OCD ADHD "
    )
    words += "o'clock Spock pinky Da y'all McDonald success\u2026this Vadodara Conan U.S."
    assert [word for word in words.split() if not wordcheck.is_known(word)] == []
    wrong = "unbefriended Morganen Shikstetmihai Hayter Eb"
    assert [word for word in wrong.split() if wordcheck.is_known(word)] == []


def test_several_places_are_heard_in_one_piece_of_sound(grey_video, monkeypatch):
    lines = _lines("we saw Tracy Morganen and then he unbefriended all of us")
    sizes = []

    def hear(path, second):
        with wave.open(path) as file:
            sizes.append(round(file.getnframes() / file.getframerate(), 1))
        return "we saw Tracy Morgan and then he unfriended all of us " * 2

    monkeypatch.setattr(wordcheck, "_hear", hear)
    monkeypatch.setattr(wordcheck, "_load_second", lambda: 0.0)
    monkeypatch.setattr(wordcheck, "_have_second_model", lambda: True)
    found = wordcheck.strange(lines)
    answers = wordcheck.listen(grey_video, lines, found, "", True, lambda *_: None)
    assert [one["text"] for one in answers] == ["Morgan", "unfriended"]
    # Both parts and a silence after each, not twice 30 seconds of work.
    assert len(sizes) == 1 and 12 < sizes[0] < 14


def test_a_download_that_breaks_goes_on_and_shows_how_far_it_is(tmp_path, monkeypatch):
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    code = f"""import pathlib, sys
file = pathlib.Path({str(blobs / "model")!r})
file.write_bytes((file.read_bytes() if file.exists() else b"") + bytes(400))
sys.exit(0 if file.stat().st_size >= 1200 else "ReadError")"""
    monkeypatch.setattr(wordcheck, "_download_folder", lambda: tmp_path)
    monkeypatch.setattr(wordcheck, "_download_command", lambda: [sys.executable, "-c", code])
    monkeypatch.setattr(wordcheck, "SECOND_BYTES", 1200)
    monkeypatch.setattr(wordcheck.time, "sleep", lambda _: None)
    said = []
    wordcheck._fetch(lambda text, _: said.append(text))
    assert (blobs / "model").stat().st_size == 1200
    assert "Downloading" in said[0] and "try 3" in said[-1]


def test_a_full_disk_is_named_before_the_download(tmp_path, monkeypatch):
    monkeypatch.setattr(wordcheck, "_download_folder", lambda: tmp_path / "models")
    usage = shutil.disk_usage(tmp_path)._replace(free=500_000_000)
    monkeypatch.setattr(wordcheck.shutil, "disk_usage", lambda _: usage)
    with pytest.raises(ValueError, match="only 0.5 GB"):
        wordcheck._fetch(lambda *_: None)


def test_the_user_sees_that_the_second_model_is_loading(grey_video, monkeypatch, capsys):
    lines, stages = _lines("we saw Tracy Morganen today"), []
    monkeypatch.setattr(wordcheck, "_have_second_model", lambda: True)
    monkeypatch.setattr("onnx_asr.load_model", lambda *_, **__: object())
    monkeypatch.setattr(wordcheck, "_hear", lambda *_: "we saw Tracy Morgan today")
    found = wordcheck.strange(lines)
    wordcheck.listen(grey_video, lines, found, "", True, lambda text, _: stages.append(text))
    assert stages == ["Loading the second model", "Listening again: 1 of 1"]
    told = capsys.readouterr().out
    assert "Loaded the second speech model in" in told and "listened to 1 place in" in told


def test_an_unsure_word_is_heard_once_more_with_more_sound(grey_video, monkeypatch):
    lines, stages, asked = (
        _lines("we saw Tracy Morganen and then he unbefriended all of us"),
        [],
        [],
    )

    def hear(path, second):
        asked.append(path)
        if len(asked) == 1:
            return "we saw Tracy Morgan and then something else with " * 2
        return "we saw Tracy Morgan and then he unfriended all of us"

    monkeypatch.setattr(wordcheck, "_hear", hear)
    monkeypatch.setattr(wordcheck, "_load_second", lambda: 0.0)
    monkeypatch.setattr(wordcheck, "_have_second_model", lambda: True)
    found = wordcheck.strange(lines)
    answers = wordcheck.listen(
        grey_video, lines, found, "", True, lambda text, _: stages.append(text)
    )
    assert [one["text"] for one in answers] == ["Morgan", "unfriended"]
    assert len(asked) == 2 and stages[-1] == "Listening to unsure words once more: 1 of 1"


def test_the_second_model_is_found_without_the_internet(tmp_path, monkeypatch):
    """Files that Relent does not need can be missing. One that it needs cannot."""
    folder = tmp_path / f"models--{wordcheck.SECOND_MODEL.replace('/', '--')}"
    snapshot = folder / "snapshots" / ("a" * 40)
    (snapshot / "onnx").mkdir(parents=True)
    (folder / "refs").mkdir()
    (folder / "refs" / "main").write_text("a" * 40, encoding="utf-8")
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path))
    for name in wordcheck.SECOND_FILES:
        assert not wordcheck._have_second_model()
        (snapshot / name).write_text("{}", encoding="utf-8")
    assert wordcheck._second_folder() == snapshot
    asked = {}
    monkeypatch.setattr("onnx_asr.load_model", lambda *_, **more: asked.update(more) or object())
    wordcheck._second_model.cache_clear()
    wordcheck._second_model()
    wordcheck._second_model.cache_clear()
    assert asked["path"] == snapshot


def test_a_single_letter_is_not_asked():
    assert wordcheck.is_known("U.") and wordcheck.is_known("P")
