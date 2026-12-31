"""API tests for timeline edits, undo/redo, versions, render, and AI clip integration."""

import time
from fractions import Fraction

import pytest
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


def _make_project(app, video_path="source.mp4", with_timeline=True):
    segments = [
        {"start": 0.0, "end": 2.0, "text": "First line here."},
        {"start": 2.0, "end": 4.0, "text": "Second line here."},
        {"start": 4.0, "end": 6.0, "text": "Third line here."},
    ]
    tl = new_timeline(Fraction(25, 1), 6.0) if with_timeline else None
    project_id = app.state.store.create_project(
        "Timeline test",
        video_path if with_timeline else None,
        {"title": "Timeline test", "transcript": "", "segments": segments, "clips": []},
        tl,
    )
    return project_id, segments


def test_edits_undo_redo_and_versions(tmp_path):
    app = server.create_app(data_dir=tmp_path / "data", vector_dir=tmp_path / "vector_db")
    pid, _ = _make_project(app)

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        # Initial state
        proj = client.get(f"/api/projects/{pid}").json()
        rev = proj["revision"]
        assert proj["can_undo"] is False
        assert proj["can_redo"] is False
        assert proj["seconds"] == pytest.approx(6.0)
        assert proj["heard"] == [0, 1, 2]

        # 1. Split
        res = client.post(
            f"/api/projects/{pid}/edits",
            json={"revision": rev, "op": {"type": "split", "clip": 1, "at": 75}},
        )
        assert res.status_code == 200
        data = res.json()
        assert len(data["timeline"]["clips"]) == 2
        assert data["can_undo"] is True
        assert data["undo_label"] == "Split piece"
        rev = data["revision"]

        # 2. Trim
        res = client.post(
            f"/api/projects/{pid}/edits",
            json={"revision": rev, "op": {"type": "trim", "clip": 1, "out": 60}},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["timeline"]["clips"][0]["out"] == 60
        rev = data["revision"]

        # 3. Save version
        v = client.post(f"/api/projects/{pid}/versions", json={"name": "Draft 1"})
        assert v.status_code == 201
        vid = v.json()["id"]
        saved_clips = v.json()["timeline"]["clips"]

        # 4. Reorder
        res = client.post(
            f"/api/projects/{pid}/edits",
            json={"revision": rev, "op": {"type": "move", "clip": 2, "to": 0}},
        )
        assert res.status_code == 200
        data = res.json()
        assert [c["id"] for c in data["timeline"]["clips"]] == [2, 1]
        rev = data["revision"]

        # 5. Delete
        res = client.post(
            f"/api/projects/{pid}/edits",
            json={"revision": rev, "op": {"type": "delete", "clip": 2}},
        )
        assert res.status_code == 200
        rev = res.json()["revision"]

        # 6. Restore version (undoable edit!)
        restored = client.post(f"/api/projects/{pid}/versions/{vid}/restore")
        assert restored.status_code == 200
        assert restored.json()["timeline"]["clips"] == saved_clips
        assert restored.json()["can_undo"] is True

        # 7. Undo / Redo round-trip
        before_undo = restored.json()["timeline"]
        u = client.post(f"/api/projects/{pid}/undo").json()
        assert u["can_redo"] is True
        r = client.post(f"/api/projects/{pid}/redo").json()
        assert r["timeline"] == before_undo


def test_line_cutting_and_errors(tmp_path):
    app = server.create_app(data_dir=tmp_path / "data", vector_dir=tmp_path / "vector_db")
    pid, _ = _make_project(app)
    no_pic_id, _ = _make_project(app, with_timeline=False)

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        # Project without picture returns 409
        assert (
            client.post(
                f"/api/projects/{no_pic_id}/edits",
                json={"revision": 0, "op": {"type": "delete", "clip": 1}},
            ).status_code
            == 409
        )
        assert client.post(f"/api/projects/{no_pic_id}/render").status_code == 409

        # Invalid edit returns 422
        bad = client.post(
            f"/api/projects/{pid}/edits",
            json={"revision": 0, "op": {"type": "delete", "clip": 1}},
        )
        assert bad.status_code == 422
        assert bad.json()["error"]

        # Cut line 1 (0-based)
        cut = client.post(
            f"/api/projects/{pid}/edits",
            json={"revision": 0, "lines": {"action": "remove", "first": 1, "last": 1}},
        )
        assert cut.status_code == 200
        assert 1 not in cut.json()["heard"]
        assert cut.json()["undo_label"] == "Cut line 2"

        # Stale revision returns 409
        stale = client.post(
            f"/api/projects/{pid}/edits",
            json={"revision": 0, "lines": {"action": "add", "first": 1, "last": 1}},
        )
        assert stale.status_code == 409

        # Bring line 1 back
        back = client.post(
            f"/api/projects/{pid}/edits",
            json={
                "revision": cut.json()["revision"],
                "lines": {"action": "add", "first": 1, "last": 1},
            },
        )
        assert back.status_code == 200
        assert 1 in back.json()["heard"]


def test_render_uses_saved_timeline_and_ai_clip_creates_proposal(tmp_path, monkeypatch):
    reels = tmp_path / "reels"
    reels.mkdir()
    rendered_calls = []

    def fake_render(video_path, timeline, lines=None, crops=None, output_name=None, report=None):
        rendered_calls.append(timeline["clips"])
        out = reels / f"fake_{len(rendered_calls)}.mp4"
        out.write_bytes(b"mp4")
        return str(out)

    monkeypatch.setattr(server, "REEL_DIR", str(reels))
    monkeypatch.setattr(server, "render_timeline", fake_render)
    # The start and the stop of a clip need a model, and no test may use a real one.
    monkeypatch.setattr(server, "clip_versions", lambda lines, kept, *_: [Version(kept, {})])
    monkeypatch.setattr(
        server,
        "select_segments_with_info",
        lambda segments, req, title="": ([segments[0]], {"parts": [range(3)], "scores": {0: 9}}),
    )

    app = server.create_app(data_dir=tmp_path / "data", vector_dir=tmp_path / "vector_db")
    pid, _ = _make_project(app)

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        original_tl = client.get(f"/api/projects/{pid}").json()["timeline"]

        # AI clip job creates a waiting proposal without touching the timeline
        clip_job_id = client.post(
            f"/api/projects/{pid}/reel", json={"request": "2 second intro"}
        ).json()["job_id"]
        clip_job = wait_for_job(client, clip_job_id)
        assert clip_job["status"] == "done", clip_job

        after_clip = client.get(f"/api/projects/{pid}").json()
        assert after_clip["revision"] == 0
        assert after_clip["timeline"]["clips"] == original_tl["clips"]
        assert after_clip["proposal"] is not None

        # Apply the proposal as one undo step
        applied = client.post(
            f"/api/projects/{pid}/proposal/apply", json={"id": after_clip["proposal"]["id"]}
        )
        assert applied.status_code == 200
        assert applied.json()["revision"] == 1
        assert applied.json()["proposal"] is None

        # Render job uses the saved timeline
        render_job_id = client.post(f"/api/projects/{pid}/render").json()["job_id"]
        render_job = wait_for_job(client, render_job_id)
        assert render_job["status"] == "done", render_job
        assert rendered_calls[-1] == applied.json()["timeline"]["clips"]

        # One undo restores the original timeline
        undone = client.post(f"/api/projects/{pid}/undo").json()
        assert undone["timeline"]["clips"] == original_tl["clips"]
