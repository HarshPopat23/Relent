"""A second reading of the video says if a clip is sure, and the app remembers what the user picks."""

import json
import time
from fractions import Fraction

import pytest
from starlette.testclient import TestClient

import server
from core import edges, finder, meaning
from core.edges import Version
from core.finder import Reading
from core.llm import LLMError
from core.timeline import new_timeline

LINES = [
    {"start": n * 5.0, "end": n * 5.0 + 4.9, "text": f"This is sentence number {n + 1}."}
    for n in range(40)
]
WISH = "30 second clip about the third sentence"


@pytest.fixture
def models(monkeypatch):
    """{model: its answer as (first, last) from 1, [] or an error}. Every question is in "asked"."""
    answers, asked = {}, []

    def chat(system, user, *, service=None, json_schema=None, **options):
        name = service.model if service else "small"
        asked.append((name, user))
        said = answers[name]
        if isinstance(said, Exception):
            raise said
        code = json_schema["properties"]["request"]["enum"][0]
        pieces = [{"first": said[0], "last": said[1]}] if said else []
        return json.dumps({"request": code, "versions": pieces})

    monkeypatch.setattr(finder, "chat", chat)
    monkeypatch.setattr(finder, "SECOND_READING", True)
    monkeypatch.setattr(finder, "READ_MODEL", "big")
    monkeypatch.setattr(finder, "_is_local", lambda service=None: True)
    return answers, asked


def read(near=(2, 3, 4)):
    return finder.second_readings(LINES, WISH, 30, "Talk", list(near))


def test_the_small_model_reads_first_and_the_best_answer_is_first(models):
    answers, asked = models
    answers |= {"small": (4, 9), "big": (3, 8)}
    assert read() == [Reading((2, 7)), Reading((3, 8))]
    assert [name for name, _ in asked] == ["small", "big"]
    # The same text for both, and no line numbers that a model could copy.
    assert asked[0][1] == asked[1][1] and '"first": FIRST' in asked[0][1]


def test_a_model_without_an_answer_is_left_out(models, monkeypatch):
    answers, asked = models
    answers |= {"small": LLMError("It stopped."), "big": []}
    assert read() == [Reading(None)]
    monkeypatch.setattr(finder, "SECOND_READING", False)
    assert read() == [] and len(asked) == 2


def test_of_a_long_video_only_the_part_around_the_clip_is_read(models, monkeypatch):
    answers, asked = models
    monkeypatch.setattr(finder, "ROOM", 1150)
    answers |= {"small": (2, 7), "big": []}
    small, big = reversed(read(near=[20, 21, 22]))
    low, high = finder.part(LINES, WISH, 30, "Talk", [20, 21, 22], finder.ROOM)
    assert 0 < low <= 20 and 23 <= high < 40
    assert small == Reading((low + 1, low + 6), whole=False) and big == Reading(None, whole=False)
    assert "sentence number 1." not in asked[0][1]
    # Without a clip nobody knows which part to read.
    assert read(near=[]) == []


@pytest.mark.parametrize(
    ("clip", "readings", "sure", "why"),
    [
        (Version([2, 3, 4], {}), [Reading((2, 4))], True, "exactly the same"),
        (Version([2, 3, 4], {}), [Reading((9, 12)), Reading((2, 4))], True, "exactly the same"),
        (Version([2, 3, 4], {}), [Reading((2, 5))], False, "not on the exact"),
        (Version([2, 3, 4], {}), [Reading((9, 12)), Reading(None)], False, "different place"),
        (Version([2, 3, 4], {}), [Reading(None)], False, "did not find this topic"),
        (Version([2, 3, 4], {}), [Reading((2, 4), whole=False)], False, "video is long"),
        (Version([2, 3, 4], {}, read=True), [Reading((2, 4))], False, "Only another reading"),
    ],
)
def test_what_makes_a_clip_sure(clip, readings, sure, why):
    said = finder.check(clip, readings)
    assert said["sure"] is sure and why in said["why"]
    assert finder.check(clip, []) is None


@pytest.fixture
def desk(tmp_path, monkeypatch):
    monkeypatch.setattr(meaning, "service", lambda: None)
    monkeypatch.setattr(edges, "EDGE_MODE", "off")
    app = server.create_app(data_dir=tmp_path / "data", vector_dir=tmp_path / "vector_db")
    result = {"title": "Talk", "transcript": "", "segments": LINES, "clips": []}
    store = app.state.store
    project = store.create_project(
        "Talk", "source.mp4", result, new_timeline(Fraction(25, 1), 200.0)
    )

    def make(client, picked=(2, 3, 4, 5, 6, 7)):
        monkeypatch.setattr(
            server,
            "select_segments_with_info",
            lambda *_: ([{**LINES[n], "line": n} for n in picked], {}),
        )
        job = client.post(f"/api/projects/{project}/reel", json={"request": WISH}).json()
        for _ in range(100):
            state = client.get(f"/api/jobs/{job['job_id']}").json()
            if state["status"] not in ("waiting", "queued", "running"):
                break
            time.sleep(0.05)
        return state, store.project(project)["proposal"]

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        yield client, f"/api/projects/{project}", store, make


def test_the_app_shows_the_sign_and_saves_the_choice(desk, models):
    client, url, store, make = desk
    answers, _ = models
    answers |= {"small": (3, 8), "big": (20, 26)}
    _, proposal = make(client)
    first = proposal["versions"][0]["lines"]
    assert proposal["check"] == first_sign(first, [(19, 25), (2, 7)])
    assert [version["by"] for version in proposal["versions"]][:2] == ["search", "reading"]
    name = proposal["id"]

    other = client.post(f"{url}/proposal/version", json={"id": name, "version": 1}).json()
    # The sign was about the first version only.
    assert "check" not in other["proposal"] and other["proposal"]["version"] == 1
    back = client.post(f"{url}/proposal/version", json={"id": name, "version": 0}).json()
    assert back["proposal"]["check"] == proposal["check"]
    edges_ = {"change": 1, "start": -1, "end": 0}
    moved = client.patch(f"{url}/proposal", json={"id": name, "edges": edges_}).json()
    assert "check" not in moved["proposal"]
    client.post(f"{url}/proposal/apply", json={"id": name})

    saved = store.choices()[0]
    assert saved["request"] == WISH and saved["details"]["applied"]
    assert saved["details"]["moved"] and saved["details"]["picked"] == 0
    assert saved["details"]["lines"] == [first[0] - 1, *first]
    store.delete_project(saved["project_id"])
    assert store.choices() == []


def first_sign(lines: list[int], pieces: list[tuple[int, int]]) -> dict:
    return finder.check(Version(lines, {}), [Reading(piece) for piece in pieces])


def test_a_discarded_clip_and_the_setting(desk, models, monkeypatch):
    client, url, store, make = desk
    answers, _ = models
    answers |= {"small": [], "big": []}
    _, proposal = make(client)
    assert proposal["check"]["sure"] is False
    client.delete(f"{url}/proposal")
    assert [choice["details"]["applied"] for choice in store.choices()] == [False]
    monkeypatch.setattr(server, "SAVE_CHOICES", False)
    make(client)
    client.delete(f"{url}/proposal")
    assert len(store.choices()) == 1


def test_the_search_finds_nothing_but_a_second_reading_does(desk, models):
    client, url, _, make = desk
    answers, _ = models
    answers |= {"small": [], "big": (3, 8)}
    _, proposal = make(client, picked=())
    assert proposal["check"]["sure"] is False and proposal["versions"][0]["by"] == "reading"
    client.delete(f"{url}/proposal")
    answers["big"] = []
    state, proposal = make(client, picked=())
    assert proposal is None and "No matching content" in state["error"]
