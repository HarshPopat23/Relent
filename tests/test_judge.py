"""The user copies the cuts for Claude and pastes the answer."""

import json

import pytest

from core import judge
from core.edges import Version
from tests.test_meaning_api import cut, desk  # noqa: F401
from tests.test_review_api import wait_for_job


@pytest.fixture
def table(desk, monkeypatch):  # noqa: F811
    monkeypatch.delenv("MEANING_MODEL")
    client, url, asked = desk
    return client, url


def place(client, url):
    made = client.get(f"{url}/review-sheet").json()
    return made, [row[6:] for row in made["text"].splitlines() if row.startswith("PLACE ")]


def answer(client, url, *places, around="{}"):
    text = around.replace("{}", json.dumps({"places": list(places)}))
    return client.post(f"{url}/review-answer", json={"text": text})


def bad(key, **more):
    said = {"viewer_believes": "Everybody should quit.", "speaker_means": "Only with savings."}
    return {"id": key, "ok": False, **said, "bring_back": [4], "cut_too": [], **more}


def test_the_sheet_has_the_words_and_the_answer_gives_a_button(table):
    client, url = table
    assert client.get(url).json()["meaning"]["judge"] == {"places": 0, "judged": 0, "found": []}
    assert cut(client, url, 3, 3)["words"]
    made, [key] = place(client, url)
    assert made["places"] == 1 and "CUT     4  But only with two years" in made["text"]
    assert "KEPT    2  You should quit your job." in made["text"]
    around = "Here is my answer:\n```json\n{}\n```\nBring the line back."
    done = answer(client, url, bad(key), around=around)
    assert done.status_code == 200, done.text
    state = done.json()["meaning"]
    [found] = state["judge"]["found"]
    assert found["bring_back"] == [[3, 3]] and found["line"] == 3 and not found["fine"]
    # The word check says the same, so it is silent now.
    assert state["words"] == [] and state["judge"]["judged"] == 1
    # The repair makes the finding go away.
    assert cut(client, url, 3, 3, "add")["judge"]["found"] == []


def test_ok_silences_the_simple_checks_until_the_cut_changes(table):
    client, url = table
    cut(client, url, 3, 3)
    _, [key] = place(client, url)
    state = answer(client, url, {"id": key, "ok": True}).json()["meaning"]
    assert state["words"] == [] and state["judge"] == {"places": 1, "judged": 1, "found": []}
    state = cut(client, url, 4, 4)
    assert state["judge"]["judged"] == 0 and state["words"]
    # Only new places are copied. With no new place the user gets all of them again.
    _, [other] = place(client, url)
    assert other != key
    answer(client, url, {"id": other, "ok": True})
    assert place(client, url)[1] == [other]


def test_the_video_waits_for_the_answer_of_claude(table, monkeypatch, tmp_path):
    import server

    client, url = table
    reel = tmp_path / "reel.mp4"
    reel.write_bytes(b"x")
    monkeypatch.setattr(server, "render_timeline", lambda *args, **kwargs: str(reel))

    def video(**body):
        job = wait_for_job(client, client.post(f"{url}/render", json=body).json()["job_id"])
        assert job["status"] == "done", job
        return job["result"]

    cut(client, url, 3, 3)
    # Without a model and without an answer nothing stops the video.
    assert video()["reel_url"]
    _, [key] = place(client, url)
    answer(client, url, bad(key))
    assert video()["meaning"] == 1 and video(anyway=True)["reel_url"]
    client.post(f"{url}/meaning/fine", json={"key": f"judge:{key}", "fine": True})
    assert video()["reel_url"]


@pytest.mark.parametrize(
    "text",
    ["", "hello", "{}", '{"places": 3}', '{"places": [{"id": "nothing", "ok": true}]}', "[]"],
)
def test_a_wrong_answer_is_explained_and_changes_nothing(table, text):
    client, url = table
    cut(client, url, 3, 3)
    done = client.post(f"{url}/review-answer", json={"text": text})
    assert done.status_code == 422 and done.json()["error"]
    assert client.get(url).json()["meaning"]["judge"]["judged"] == 0


def test_strange_repairs_are_left_out(table):
    client, url = table
    cut(client, url, 2, 3)
    _, [key] = place(client, url)
    strange = bad(
        key, bring_back=[3, 4, 2, 99, "4", True, -5], cut_too=[2, 4], viewer_believes=None
    )
    [found] = answer(client, url, strange).json()["meaning"]["judge"]["found"]
    assert (found["bring_back"], found["cut_too"], found["believes"]) == ([[2, 3]], [[1, 1]], "")


def test_a_long_answer_is_refused():
    with pytest.raises(judge.AnswerError):
        judge.read_answer("x" * (judge.MAX_ANSWER + 1), None)


def clip(client, url, app_lines=(1, 2, 5)):
    """A clip that waits for "Apply"."""
    import server

    def select(lines, request, video):
        return [{**lines[n], "line": n} for n in app_lines], {"parts": [], "scores": {}}

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(server, "select_segments_with_info", select)
        patch.setattr(server, "clip_versions", lambda lines, kept, *_: [Version(kept, {})])
        job = client.post(f"{url}/reel", json={"request": "a clip"}).json()["job_id"]
        assert wait_for_job(client, job)["status"] == "done"
    return client.get(url).json()["proposal"]


def words(proposal):
    return [change["added"] for change in proposal["changes"] if change["accepted"]]


def test_a_clip_is_judged_and_repaired_before_apply(table):
    client, url = table
    made = clip(client, url)
    assert words(made) == [[1, 2], [5]] and made["judge"]["judged"] == 0
    sheet, keys = place(client, url)
    assert sheet["places"] == made["judge"]["places"] == len(keys)
    first = next(
        key
        for key in keys
        if "CUT     4" in sheet["text"].split(f"PLACE {key}")[1].split("PLACE")[0]
    )
    fine = [{"id": key, "ok": True} for key in keys if key != first]
    state = answer(client, url, bad(first), *fine).json()
    [found] = state["proposal"]["judge"]["found"]
    assert found["key"] == f"judge:{first}" and state["revision"] == 0
    done = client.post(f"{url}/review-repair", json={"key": found["key"]})
    assert done.status_code == 200, done.text
    new = done.json()["proposal"]
    assert words(new) == [[1, 2, 3], [5]] and new["id"] == made["id"]
    assert new["judge"]["found"] == []
    # The answers go with the clip when it is applied.
    _, keys = place(client, url)
    answer(client, url, *[{"id": key, "ok": True} for key in keys])
    applied = client.post(f"{url}/proposal/apply", json={"id": new["id"]}).json()
    judged = applied["meaning"]["judge"]
    assert judged["places"] == judged["judged"] > 0 and applied["heard"] == [1, 2, 3, 5]


def test_a_passage_that_was_left_out_stays_in_the_list(table):
    client, url = table
    made = clip(client, url)
    body = {"id": made["id"], "accepted": {"2": False}}
    assert client.patch(f"{url}/proposal", json=body).json()["proposal"]["judge"]["places"]
    _, keys = place(client, url)
    answer(client, url, *[bad(key) for key in keys])
    new = client.post(f"{url}/review-repair", json={}).json()["proposal"]
    assert [change["added"] for change in new["changes"]] == [[1, 2, 3], [5]]
    assert [change["accepted"] for change in new["changes"]] == [True, False]
    assert [change["id"] for change in new["changes"]] == [1, 2]


def test_all_repairs_of_an_edit_are_one_step(table):
    client, url = table
    cut(client, url, 3, 3)
    cut(client, url, 5, 5)
    _, keys = place(client, url)
    answer(client, url, *[bad(key, bring_back=[4, 6], cut_too=[1]) for key in keys])
    done = client.post(f"{url}/review-repair", json={}).json()
    assert done["heard"] == [1, 2, 3, 4, 5, 6] and done["revision"] == 3
    assert client.post(f"{url}/review-repair", json={}).status_code == 422
    assert client.post(f"{url}/undo").json()["heard"] == [0, 1, 2, 4, 6]


def test_a_repair_cannot_empty_the_clip(table):
    client, url = table
    clip(client, url, (2,))
    _, keys = place(client, url)
    answer(client, url, *[bad(key, bring_back=[], cut_too=[3]) for key in keys])
    done = client.post(f"{url}/review-repair", json={})
    assert done.status_code == 422 and "no speech" in done.json()["error"]
    assert client.post(f"{url}/review-repair", json={"key": 3}).status_code == 422


def test_the_task_has_all_checks_and_the_same_answer_format():
    from core.judge import TASK

    assert all(
        word in TASK for word in ("1. JOIN", "2. START", "3. END", "4. JOKE", '"bring_back"')
    )
