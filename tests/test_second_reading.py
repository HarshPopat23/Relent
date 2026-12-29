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


def better(clips, *pieces, whole=True, seconds=30):
    """better_first with these clips (first, last, from a reading), and these readings."""
    versions = [Version(list(range(a, b + 1)), {}, read) for a, b, read in clips]
    readings = [Reading(piece, whole) for piece in pieces]
    found, moved = finder.better_first(LINES, versions, readings, WISH, seconds, "Talk")
    return [(version.lines[0], version.lines[-1]) for version in found], moved


def test_the_readings_move_a_clip_only_when_both_want_the_same_other_place(monkeypatch):
    monkeypatch.setattr(edges, "EDGE_MODE", "off")
    clips = [(2, 7, False), (20, 25, True), (9, 14, False)]
    assert better(clips, (20, 25), (21, 26)) == ([(20, 25), (2, 7), (9, 14)], True)
    same = [(2, 7), (20, 25), (9, 14)]
    for pieces in (
        [(20, 25)],  # One reading alone
        [(20, 25), None],  # The other one found nothing
        [(20, 25), (30, 35)],  # Two other places
        [(20, 25), (4, 9)],  # One agrees with the clip
    ):
        assert better(clips, *pieces) == (same, False)
    assert better(clips, (20, 25), (21, 26), whole=False) == (same, False)
    assert better([(20, 25, True), (2, 7, True)], (2, 7), (2, 7))[1] is False
    assert finder.better_first(LINES, [], [], WISH, 30) == ([], False)
    # With this setting only the best model reads, and it decides alone.
    monkeypatch.setattr(finder, "ONE_READING", True)
    monkeypatch.setattr(finder, "READ_MODEL", "big")
    assert better(clips, (20, 25))[1] is True
    monkeypatch.setattr(finder, "READ_MODEL", "")
    assert better(clips, (20, 25))[1] is False


def test_a_reading_that_is_too_long_still_shows_the_place(monkeypatch):
    monkeypatch.setattr(edges, "EDGE_MODE", "off")
    found, moved = better([(2, 7, False), (9, 14, False)], (20, 31), (20, 32))
    first, last = found[0]
    assert moved and found[1:] == [(2, 7), (9, 14)] and 20 <= first < last <= 31
    assert LINES[last]["end"] - LINES[first]["start"] <= 30 * edges.LONGEST


def test_one_reading_is_only_of_the_best_model(models, monkeypatch):
    answers, asked = models
    answers |= {"big": (3, 8)}
    monkeypatch.setattr(finder, "ONE_READING", True)
    assert read() == [Reading((2, 7))] and [name for name, _ in asked] == ["big"]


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
    assert saved["details"]["undone"] is False
    # A clip that the user takes back is not a good example, until he takes it again.
    for step, undone in (("undo", True), ("redo", False), ("undo", True)):
        client.post(f"{url}/{step}")
        assert store.choices()[0]["details"]["undone"] is undone
    store.delete_project(saved["project_id"])
    assert store.choices() == []


def test_the_app_shows_the_place_of_the_readings_first(desk, models):
    client, url, store, make = desk
    answers, _ = models
    answers |= {"small": (20, 26), "big": (20, 25)}
    _, proposal = make(client)
    assert [version["by"] for version in proposal["versions"]][:2] == ["reading", "search"]
    assert proposal["versions"][0]["lines"][0] == 19 and proposal["check"]["sure"] is False
    assert "found a better one" in proposal["check"]["why"]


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
