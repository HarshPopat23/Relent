"""Claude finds a clip in a chat, and the user picks one of its versions."""

import json
from fractions import Fraction

import pytest
from starlette.testclient import TestClient

import server
from core import finder, meaning
from core.timeline import new_timeline

LINES = [
    {"start": n * 5.0, "end": n * 5.0 + 4.5, "text": f"This is sentence number {n + 1}."}
    for n in range(12)
]
WISH = "30 second clip about the third sentence"


def answer(*pieces, wish=WISH, lines=LINES) -> str:
    versions = [{"first": first, "last": last} for first, last in pieces]
    return json.dumps({"request": finder.request_id(lines, wish), "versions": versions})


def test_the_sheet_has_the_whole_video_and_the_request_last():
    text = finder.sheet(LINES, WISH, 30, "My talk")
    assert "[1] (0 s) This is sentence number 1." in text and "[12] (55 s)" in text
    rest = text.split("[12] ")[1]
    assert "REQUEST: the third sentence\nLENGTH: about 30 seconds" in rest
    assert finder.request_id(LINES, WISH) in rest and "My talk" in text


def test_an_answer_in_a_chat_is_read():
    text = "Here you are:\n```json\n" + answer((3, 8), (2, 8), (3, 8)) + "\n```"
    assert finder.read_answer(text, LINES, WISH, 30) == [[2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7]]
    assert finder.read_answer(answer(), LINES, WISH, 30) == []
    # Bad pieces are left out: lines that do not exist, the wrong order, and far too long.
    assert finder.read_answer(answer((8, 3), (0, 4), (9, 40), (4, 9)), LINES, WISH, 15) == [
        [3, 4, 5, 6, 7, 8]
    ]


@pytest.mark.parametrize(
    ("text", "says"),
    [
        ("no json", "not the answer"),
        ('{"places": []}', "not the answer"),
        (answer((3, 8), wish="another wish"), "another request"),
        (answer((3, 8), lines=LINES[:9]), "another request"),
        (answer((1, 12)), "do not fit"),
        (answer(("3", None)), "do not fit"),
    ],
)
def test_a_wrong_answer_says_why(text, says):
    with pytest.raises(finder.FindError, match=says):
        finder.read_answer(text, LINES, WISH, 15)


@pytest.fixture
def desk(tmp_path, monkeypatch):
    monkeypatch.setattr(meaning, "service", lambda: None)
    app = server.create_app(data_dir=tmp_path / "data", vector_dir=tmp_path / "vector_db")
    result = {"title": "Talk", "transcript": "", "segments": LINES, "clips": []}
    project = app.state.store.create_project(
        "Talk", "source.mp4", result, new_timeline(Fraction(25, 1), 60.0)
    )
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        yield client, f"/api/projects/{project}"


def heard_lines(state: dict) -> list[int]:
    return [line for change in state["proposal"]["changes"] for line in change["added"]]


def test_find_pick_repair_and_apply(desk):
    client, url = desk
    sheet = client.post(f"{url}/find-sheet", json={"request": WISH}).json()["text"]
    assert "sentence number 12" in sheet
    text = answer((3, 8), (2, 7), (5, 10))
    made = client.post(f"{url}/find-answer", json={"request": WISH, "text": text}).json()
    assert heard_lines(made) == [2, 3, 4, 5, 6, 7] and made["proposal"]["title"] == WISH
    assert [v["lines"][0] for v in made["proposal"]["versions"]] == [2, 1, 4]
    assert made["proposal"]["versions"][0]["seconds"] == pytest.approx(29.5, abs=1)

    name = made["proposal"]["id"]
    other = client.post(f"{url}/proposal/version", json={"id": name, "version": 2}).json()
    assert heard_lines(other) == [4, 5, 6, 7, 8, 9]
    assert (other["proposal"]["id"], other["proposal"]["version"]) == (name, 2)
    # A change by hand keeps the versions, and picking one again takes the change back.
    edges = {"change": 1, "start": -1, "end": 0}
    moved = client.patch(f"{url}/proposal", json={"id": name, "edges": edges}).json()
    assert heard_lines(moved)[0] == 3 and len(moved["proposal"]["versions"]) == 3
    again = client.post(f"{url}/proposal/version", json={"id": name, "version": 2}).json()
    assert heard_lines(again)[0] == 4
    done = client.post(f"{url}/proposal/apply", json={"id": name}).json()
    assert done["heard"] == [4, 5, 6, 7, 8, 9]


def test_wrong_calls_change_nothing(desk):
    client, url = desk

    def post(path, **body):
        return client.post(f"{url}/{path}", json=body)

    assert post("find-sheet", request=" ").status_code == 422
    assert post("find-sheet", request="x" * 501).status_code == 422
    assert post("find-answer", request=WISH, text="").status_code == 422
    empty = post("find-answer", request=WISH, text=answer())
    assert empty.status_code == 422 and "does not talk about" in empty.json()["error"]
    assert post("proposal/version", id="x", version=0).status_code == 404
    made = post("find-answer", request=WISH, text=answer((3, 8))).json()
    name = made["proposal"]["id"]
    assert post("find-answer", request=WISH, text=answer((2, 7))).status_code == 409
    for number in (1, -1, "0", True):
        assert post("proposal/version", id=name, version=number).status_code == 422
