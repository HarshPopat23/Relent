"""The meaning check stays right after every change: suggestions, edits by hand and the video."""

import json
from fractions import Fraction

import pytest
from starlette.testclient import TestClient

import server
from core import meaning, voices
from core.timeline import new_timeline
from tests.test_review_api import wait_for_job

TEXTS = [
    "Welcome back.",
    "You should quit your job.",
    "It is a big step.",
    "But only with two years of savings.",
    "My sister did it.",
    "Now to the next question.",
    "Thank you.",
]


def reply(system, text, **options):
    if system == meaning.MEANT_PROMPT:
        return json.dumps({"agrees": False})
    rows = text.splitlines()
    number = next((n for n, row in enumerate(rows, 1) if "CUT" in row and "savings" in row), 0)
    advice = any("KEPT" in row and "quit your job" in row for row in rows)
    return json.dumps(
        {
            "listener_believes": "Everybody should quit.",
            "speaker_meant": "Only with savings.",
            "lost_line": number,
            "rule": "condition",
            "changed": bool(number and advice),
        }
    )


@pytest.fixture
def desk(tmp_path, monkeypatch):
    """A client, the address of a project, and the questions that the model got."""
    asked = []

    def chat(system, text, **options):
        asked.append(text)
        return reply(system, text)

    monkeypatch.setattr(meaning, "chat", chat)
    monkeypatch.setenv("MEANING_MODEL", "small")
    monkeypatch.setattr(voices, "in_video", lambda path, lines, report: [0, 1, 1, 1, 1, 0, 0])
    monkeypatch.setattr(server, "plan_edits", plan)
    app = server.create_app(data_dir=tmp_path / "data", vector_dir=tmp_path / "vector_db")
    video = tmp_path / "source.mp4"
    video.write_bytes(b"x")
    segments = [{"start": n * 2.0, "end": n * 2 + 1.8, "text": t} for n, t in enumerate(TEXTS)]
    project = app.state.store.create_project(
        "Meaning", str(video), {"segments": segments}, new_timeline(Fraction(25), 14)
    )
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        yield client, f"/api/projects/{project}", asked


def plan(request, timeline, lines, **options):
    op = {"type": "remove", "in": 100, "out": 197}
    return [{"op": op, "label": "Cut lines 3 to 4", "reason": ""}], "", []


def cut(client, url, first, last, action="remove"):
    revision = client.get(url).json()["revision"]
    lines = {"action": action, "first": first, "last": last}
    done = client.post(f"{url}/edits", json={"revision": revision, "lines": lines})
    assert done.status_code == 200, done.text
    return done.json()["meaning"]


def check(client, url):
    job = wait_for_job(client, client.post(f"{url}/meaning", json={}).json()["job_id"])
    assert job["status"] == "done", job
    return client.get(url).json()


def test_a_moved_edge_is_checked_again(desk):
    client, url, asked = desk
    job = client.post(f"{url}/edit-request", json={"request": "Cut it"}).json()["job_id"]
    assert wait_for_job(client, job)["status"] == "done"
    project = client.get(url).json()
    proposal = project["proposal"]
    assert proposal["changes"][0]["meaning"][0]["line"] == 3
    assert [line["speaker"] for line in project["segments"]] == [0, 1, 1, 1, 1, 0, 0]
    assert "2 KEPT Speaker 2: You should quit your job." in asked[0]

    def patch(**body):
        done = client.patch(f"{url}/proposal", json={"id": proposal["id"], **body})
        assert done.status_code == 200, done.text
        return done.json()["proposal"]

    # Longer: the old warning is not shown as the answer for the new cut.
    longer = patch(edges={"change": 1, "start": 0, "end": 1})
    assert "meaning" not in longer["changes"][0] and longer["meaning"]["waiting"] == 1
    checked = check(client, url)["proposal"]
    assert checked["meaning"]["waiting"] == 0 and checked["changes"][0]["meaning"][0]["line"] == 3
    # Back again: the answer is known, so nothing waits.
    questions = len(asked)
    assert patch(edges={"change": 1, "start": 0, "end": -1})["meaning"]["waiting"] == 0
    assert patch(accepted={"1": False})["meaning"]["waiting"] == 0
    assert len(asked) == questions


def test_an_edit_by_hand_is_checked_too(desk):
    client, url, asked = desk
    assert client.get(url).json()["meaning"]["waiting"] == 0
    state = cut(client, url, 3, 3)
    assert (state["waiting"], state["found"], asked) == (1, [], [])
    state = check(client, url)["meaning"]
    [found] = state["found"]
    assert found["line"] == 3 and not found["fine"] and state["waiting"] == 0
    # The button brings the sentence back, and the warning is gone.
    assert cut(client, url, 3, 3, "add")["found"] == []
    # Undo makes the same cut again. Its answer is known.
    assert client.post(f"{url}/undo").json()["meaning"]["found"] == [found]


def test_the_video_waits_for_an_open_finding(desk, monkeypatch, tmp_path):
    client, url, _ = desk
    made = []

    def render(path, timeline, lines, crops=None, report=None):
        made.append(timeline)
        reel = tmp_path / "reel.mp4"
        reel.write_bytes(b"x")
        return str(reel)

    monkeypatch.setattr(server, "render_timeline", render)

    def video(**body):
        job = wait_for_job(client, client.post(f"{url}/render", json=body).json()["job_id"])
        assert job["status"] == "done", job
        return job["result"]

    cut(client, url, 3, 3)
    stopped = video()
    assert stopped["meaning"] == 1 and stopped["reel_url"] is None and not made
    assert video(anyway=True)["reel_url"] and len(made) == 1
    [found] = client.get(url).json()["meaning"]["found"]
    state = client.post(f"{url}/meaning/fine", json={"key": found["key"]}).json()["meaning"]
    assert state["found"][0]["fine"]
    assert video()["reel_url"] and len(made) == 2
    client.post(f"{url}/meaning/fine", json={"key": found["key"], "fine": False})
    assert video()["meaning"] == 1
    # Another cut is another question, also when the first one was fine.
    assert client.post(f"{url}/meaning/fine", json={"key": ""}).status_code == 422


def test_a_broken_model_never_stops_the_video(desk, monkeypatch, tmp_path):
    client, url, _ = desk

    def fail(*args, **kwargs):
        raise meaning.LLMError("Could not reach the AI service.")

    monkeypatch.setattr(meaning, "chat", fail)
    reel = tmp_path / "reel.mp4"
    reel.write_bytes(b"x")
    monkeypatch.setattr(server, "render_timeline", lambda *args, **kwargs: str(reel))
    cut(client, url, 3, 3)
    job = wait_for_job(client, client.post(f"{url}/meaning", json={}).json()["job_id"])
    assert "Could not reach" in job["result"]["note"]
    assert client.get(url).json()["meaning"]["waiting"] == 1
    job = wait_for_job(client, client.post(f"{url}/render", json={}).json()["job_id"])
    assert job["status"] == "done" and job["result"]["reel_url"]


def test_without_a_model_the_word_checks_still_work(desk, monkeypatch):
    client, url, asked = desk
    monkeypatch.delenv("MEANING_MODEL")
    state = cut(client, url, 5, 5)
    assert not state["on"] and state["waiting"] == 0 and asked == []
    assert client.post(f"{url}/meaning", json={}).status_code == 409


def test_word_checks_also_look_at_cuts_by_hand(desk, monkeypatch):
    client, url, asked = desk
    monkeypatch.delenv("MEANING_MODEL")
    state = cut(client, url, 3, 3)
    [item] = state["words"]
    assert item["line"] == 3 and "savings" in item["text"] and not item["fine"]
    body = {"key": item["key"], "fine": True}
    state = client.post(f"{url}/meaning/fine", json=body).json()["meaning"]
    assert state["words"][0]["fine"] and asked == []
