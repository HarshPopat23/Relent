"""Tests for AI suggestions (proposals), review routes, warnings, and safe text rendering."""

import time
from fractions import Fraction
from pathlib import Path

from starlette.testclient import TestClient

import server
from core.edges import Version
from core.timeline import new_timeline


def wait_for_job(client, job_id, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in {"done", "failed", "cancelled"}:
            return job
        time.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not finish in time.")


def _make_three_passage_project(app):
    segments = [
        {"start": 0.0, "end": 4.0, "text": "Passage one introduces the diet."},
        {"start": 10.0, "end": 14.0, "text": "Passage two talks about daily walks."},
        {"start": 20.0, "end": 24.0, "text": "Passage three gives the result."},
        {"start": 24.1, "end": 28.0, "text": "But it will not make you lose weight."},
    ]
    tl = new_timeline(Fraction(25, 1), 30.0)
    pid = app.state.store.create_project(
        "Review test",
        "source.mp4",
        {"title": "Review test", "transcript": "", "segments": segments, "clips": []},
        tl,
    )
    return pid, segments, tl


def test_suggestion_leaves_timeline_unchanged_and_apply_is_one_undo_step(tmp_path, monkeypatch):
    app = server.create_app(data_dir=tmp_path / "data", vector_dir=tmp_path / "vector_db")
    pid, segments, orig_tl = _make_three_passage_project(app)
    monkeypatch.setattr(
        server,
        "select_segments_with_info",
        lambda segs, req, title="": (
            [segs[0], segs[1], segs[2]],
            {"parts": [range(0, 1), range(1, 2), range(2, 4)], "scores": {0: 14, 1: 8, 2: 9}},
        ),
    )
    # tests/test_thoughts.py checks that a clip keeps the "But". Here it must be missing.
    monkeypatch.setattr(server, "clip_versions", lambda lines, kept, *_: [Version(kept, {})])

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        jid = client.post(f"/api/projects/{pid}/reel", json={"request": "diet tips"}).json()[
            "job_id"
        ]
        done = wait_for_job(client, jid)
        assert done["status"] == "done", done

        proj = client.get(f"/api/projects/{pid}").json()
        assert proj["revision"] == 0
        assert proj["timeline"]["clips"] == orig_tl["clips"]

        prop = proj["proposal"]
        assert len(prop["changes"]) == 3
        assert "Ranked first" in prop["changes"][0]["reason"]
        assert "Scored 8 out of 10" in prop["changes"][1]["reason"]

        # Unknown change id -> 422
        assert (
            client.patch(
                f"/api/projects/{pid}/proposal", json={"id": prop["id"], "accepted": {"99": False}}
            ).status_code
            == 422
        )

        # Leave out passage 2 of 3 -> warning about "But it will not make you lose weight."
        patch_res = client.patch(
            f"/api/projects/{pid}/proposal", json={"id": prop["id"], "accepted": {"2": False}}
        )
        assert patch_res.status_code == 200
        data = patch_res.json()
        assert any("But it will not make you lose weight." in w for w in data["warnings"])

        # Preview gives exactly passages 1 and 3 without saving
        # Moving an edge and back changes nothing in the end. A wrong step is refused.
        url = f"/api/projects/{pid}/proposal"
        before = client.get(f"/api/projects/{pid}").json()["proposal"]["changes"][0]["added"]
        for step in (-1, 1) if len(before) > 1 else ():
            edges = {"change": 1, "start": 0, "end": step}
            moved = client.patch(url, json={"id": prop["id"], "edges": edges})
            assert moved.status_code == 200
        after = client.get(f"/api/projects/{pid}").json()["proposal"]["changes"][0]["added"]
        assert after == before
        for edges in ({"change": 1, "start": -9999}, {"change": 77, "start": 1}, {"change": "1"}):
            res = client.patch(url, json={"id": prop["id"], "edges": edges})
            assert res.status_code == 422
        preview = client.get(f"/api/projects/{pid}/proposal/preview").json()
        assert len(preview["timeline"]["clips"]) == 2
        assert client.get(f"/api/projects/{pid}").json()["revision"] == 0

        # Apply saves "Before: diet tips" version and is 1 undo step
        applied = client.post(f"/api/projects/{pid}/proposal/apply", json={"id": prop["id"]})
        assert applied.status_code == 200
        assert applied.json()["proposal"] is None
        assert applied.json()["revision"] == 1
        assert len(applied.json()["timeline"]["clips"]) == 2

        versions = client.get(f"/api/projects/{pid}/versions").json()["versions"]
        assert any(v["name"] == "Before: diet tips" for v in versions)

        undone = client.post(f"/api/projects/{pid}/undo").json()
        assert undone["timeline"]["clips"] == orig_tl["clips"]


def test_stale_suggestion_returns_409_and_changes_nothing(tmp_path, monkeypatch):
    app = server.create_app(data_dir=tmp_path / "data", vector_dir=tmp_path / "vector_db")
    pid, _, _ = _make_three_passage_project(app)
    monkeypatch.setattr(
        server,
        "select_segments_with_info",
        lambda segs, req, title="": (
            [segs[0]],
            {"parts": [range(0, 4)], "scores": {0: 9}},
        ),
    )

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        jid = client.post(f"/api/projects/{pid}/reel", json={"request": "intro"}).json()["job_id"]
        wait_for_job(client, jid)
        prop_id = client.get(f"/api/projects/{pid}").json()["proposal"]["id"]

        # Hand edit advances revision
        edit = client.post(
            f"/api/projects/{pid}/edits",
            json={"revision": 0, "op": {"type": "split", "clip": 1, "at": 200}},
        )
        assert edit.status_code == 200
        before_apply = edit.json()["timeline"]["clips"]

        # Apply stale proposal -> 409, keeps proposal and timeline intact
        res = client.post(f"/api/projects/{pid}/proposal/apply", json={"id": prop_id})
        assert res.status_code == 409
        after = client.get(f"/api/projects/{pid}").json()
        assert after["timeline"]["clips"] == before_apply
        assert after["proposal"]["id"] == prop_id


def test_script_tag_in_transcript_is_returned_and_rendered_as_plain_text(tmp_path):
    xss = "<img src=x onerror=alert(1)>"
    app = server.create_app(data_dir=tmp_path / "data", vector_dir=tmp_path / "vector_db")
    pid = app.state.store.create_project(
        "XSS test",
        None,
        {"title": xss, "transcript": xss, "segments": [{"start": 0.0, "end": 1.0, "text": xss}]},
        None,
    )
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        proj = client.get(f"/api/projects/{pid}").json()
        assert proj["segments"][0]["text"] == xss

    for path in Path("frontend/src").rglob("*.jsx"):
        assert "dangerouslySetInnerHTML" not in path.read_text(encoding="utf-8")


def test_a_natural_pause_does_not_split_a_clip(tmp_path, monkeypatch):
    app = server.create_app(data_dir=tmp_path / "data", vector_dir=tmp_path / "vector_db")
    segments = [
        {"start": 1.0 + 4 * i, "end": 4.0 + 4 * i, "text": f"Sentence number {i}."}
        for i in range(6)
    ]
    # Shorter cuts are not made at all.
    segments[4] |= {"end": 27.0}
    segments[5] |= {"start": 27.5, "end": 29.5}
    result = {"title": "x", "summary": "# Overview\nA coach talks.", "segments": segments}
    pid = app.state.store.create_project("My talk", "v.mp4", result, new_timeline(Fraction(25), 30))
    asked = []

    def select(lines, request, video):
        asked.append(video)
        chosen = [{**lines[i], "line": i} for i in (1, 2, 3, 5)]
        return chosen, {"parts": [], "scores": {}}

    monkeypatch.setattr(server, "select_segments_with_info", select)
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        job = client.post(f"/api/projects/{pid}/reel", json={"request": "a clip"}).json()["job_id"]
        for _ in range(200):
            if client.get(f"/api/jobs/{job}").json()["status"] == "done":
                break
            time.sleep(0.02)
        changes = client.get(f"/api/projects/{pid}").json()["proposal"]["changes"]
    assert [change["added"] for change in changes] == [[1, 2, 3], [5]]
    assert asked == ["My talk. A coach talks."]
