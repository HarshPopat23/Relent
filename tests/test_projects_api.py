"""Tests for saved projects, background jobs, and per-project search stores."""

import threading
import time
from fractions import Fraction

import pytest
from starlette.testclient import TestClient

import server
from core import vector_store


def wait_for_job(client, job_id, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in {"done", "failed", "cancelled"}:
            return job
        time.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not finish in time.")


def test_two_projects_keep_separate_search_files(tmp_path, monkeypatch, fake_openai):
    vec_dir = tmp_path / "vector_db"
    downloads = tmp_path / "downloads"
    downloads.mkdir()
    monkeypatch.setattr(server, "DOWNLOAD_DIR", str(downloads))
    monkeypatch.setattr(server, "resolve_source", lambda s: s)

    transcripts = {
        "one.mp4": "Alpha topic is strictly about solar batteries.",
        "two.mp4": "Beta topic is strictly about ocean currents.",
    }

    def fake_pipeline(source, report=None, project_id="cli"):
        text = transcripts[source]
        vector_store.build_vector_store(text, project_id=project_id)
        return {
            "title": source,
            "subtitle": "",
            "transcript": text,
            "segments": [],
            "video_path": None,
            "summary": "",
            "action_items": "",
            "key_decisions": "",
            "open_questions": "",
        }

    monkeypatch.setattr(server, "run_pipeline", fake_pipeline)
    app = server.create_app(data_dir=tmp_path / "data", vector_dir=vec_dir)
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        j1 = wait_for_job(
            client, client.post("/api/process", json={"source": "one.mp4"}).json()["job_id"]
        )
        j2 = wait_for_job(
            client, client.post("/api/process", json={"source": "two.mp4"}).json()["job_id"]
        )
        p1 = j1["result"]["project_id"]
        p2 = j2["result"]["project_id"]

        assert (vec_dir / f"{p1}.sqlite3").is_file()
        assert (vec_dir / f"{p2}.sqlite3").is_file()

        assert (
            client.post(f"/api/projects/{p1}/chat", json={"question": "solar"}).status_code == 200
        )
        msg1 = fake_openai.requests[-1]["messages"][1]["content"]
        assert "solar batteries" in msg1 and "ocean currents" not in msg1

        assert (
            client.post(f"/api/projects/{p2}/chat", json={"question": "ocean"}).status_code == 200
        )
        msg2 = fake_openai.requests[-1]["messages"][1]["content"]
        assert "ocean currents" in msg2 and "solar batteries" not in msg2


def test_projects_survive_server_restart(tmp_path):
    data_dir = tmp_path / "data"
    vec_dir = tmp_path / "vector_db"

    app1 = server.create_app(data_dir=data_dir, vector_dir=vec_dir)
    project_id = app1.state.store.create_project(
        "Saved talk",
        None,
        {
            "title": "Saved talk",
            "transcript": "Hello world.",
            "segments": [{"start": 0.0, "end": 1.0, "text": "Hello world."}],
            "chat_history": [{"question": "Hi?", "answer": "Hello."}],
            "clips": [],
        },
        None,
    )

    app2 = server.create_app(data_dir=data_dir, vector_dir=vec_dir)
    with TestClient(app2, base_url="http://127.0.0.1:8000") as client:
        items = client.get("/api/projects").json()["projects"]
        assert [p["id"] for p in items] == [project_id]
        detail = client.get(f"/api/projects/{project_id}").json()
        assert detail["name"] == "Saved talk"
        assert detail["chat_history"] == [{"question": "Hi?", "answer": "Hello."}]


def test_job_reports_progress_can_be_cancelled_and_shows_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "resolve_source", lambda s: s)
    entered = threading.Event()
    release = threading.Event()

    def slow_pipeline(source, report=None, project_id="cli"):
        if source == "fail.mp4":
            raise RuntimeError("Transcription engine failed.")
        report("Getting the video", 0.2)
        entered.set()
        release.wait(timeout=3.0)
        report("Writing notes", 0.7)
        return {"title": "Done", "transcript": "", "segments": [], "video_path": None}

    monkeypatch.setattr(server, "run_pipeline", slow_pipeline)
    app = server.create_app(data_dir=tmp_path / "data", vector_dir=tmp_path / "vector_db")
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        # 1. Progress & cancel
        job_id = client.post("/api/process", json={"source": "slow.mp4"}).json()["job_id"]
        assert entered.wait(timeout=2.0)
        running = client.get(f"/api/jobs/{job_id}").json()
        assert running["status"] == "running"
        assert running["progress"] == pytest.approx(0.2)
        assert running["stage"] == "Getting the video"

        cancel_res = client.post(f"/api/jobs/{job_id}/cancel").json()
        assert cancel_res["cancelled"] is True
        release.set()
        cancelled = wait_for_job(client, job_id)
        assert cancelled["status"] == "cancelled"

        # 2. Failed job shows its message
        fail_id = client.post("/api/process", json={"source": "fail.mp4"}).json()["job_id"]
        failed = wait_for_job(client, fail_id)
        assert failed["status"] == "failed"
        assert failed["error"] == "Transcription engine failed."


def test_delete_keeps_media_root_file_intact_and_deletes_db_and_vector_store(tmp_path, monkeypatch):
    downloads = tmp_path / "downloads"
    downloads.mkdir()
    media_root = tmp_path / "media_root"
    media_root.mkdir()
    vec_dir = tmp_path / "vector_db"
    vec_dir.mkdir()

    external_video = media_root / "original.mp4"
    external_video.write_bytes(b"keep-me")
    monkeypatch.setattr(server, "DOWNLOAD_DIR", str(downloads))
    monkeypatch.setenv("RELENT_MEDIA_ROOT", str(media_root))

    app = server.create_app(data_dir=tmp_path / "data", vector_dir=vec_dir)
    project_id = app.state.store.create_project(
        "External", str(external_video), {"transcript": "", "segments": [], "clips": []}, None
    )
    vec_file = vec_dir / f"{project_id}.sqlite3"
    vec_file.write_bytes(b"index")

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        res = client.delete(f"/api/projects/{project_id}")
        assert res.status_code == 200
        assert client.get(f"/api/projects/{project_id}").status_code == 404

    assert external_video.is_file()
    assert external_video.read_bytes() == b"keep-me"
    assert not vec_file.exists()


@pytest.mark.parametrize("bad_id", ["..%2Fx", "BAD_ID", "a-b", "a" * 41])
def test_bad_project_id_returns_404_and_creates_no_file(tmp_path, bad_id):
    vec_dir = tmp_path / "vector_db"
    vec_dir.mkdir()
    app = server.create_app(data_dir=tmp_path / "data", vector_dir=vec_dir)
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        assert client.get(f"/api/projects/{bad_id}").status_code == 404
        assert client.patch(f"/api/projects/{bad_id}", json={"name": "X"}).status_code == 404
        assert client.delete(f"/api/projects/{bad_id}").status_code == 404
        assert (
            client.post(f"/api/projects/{bad_id}/chat", json={"question": "hi"}).status_code == 404
        )
        assert (
            client.post(f"/api/projects/{bad_id}/reel", json={"request": "1 min"}).status_code
            == 404
        )
        assert client.get(f"/api/projects/{bad_id}/video").status_code == 404
        assert client.get(f"/api/projects/{bad_id}/download/summary").status_code == 404
    assert list(vec_dir.iterdir()) == []


def test_a_slow_answer_keeps_work_saved_meanwhile(tmp_path, monkeypatch):
    app = server.create_app(data_dir=tmp_path / "data", vector_dir=tmp_path / "vector_db")
    store = app.state.store
    project_id = store.create_project("Talk", None, {"transcript": "Hello."}, None)

    def slow_answer(engine, question):
        store.change_result(project_id, lambda result: result.update({"clips": [{"script": "a"}]}))
        return "An answer"

    monkeypatch.setattr(server, "ask_question", slow_answer)
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        for number in (1, 2):
            sent = client.post(f"/api/projects/{project_id}/chat", json={"question": "Who?"})
            assert len(sent.json()["history"]) == number
    result = store.project(project_id)["result"]
    assert result["clips"] == [{"script": "a"}] and len(result["chat_history"]) == 2
    assert store.change_result("missing", lambda result: None) is None


def test_a_new_video_knows_its_speakers_without_a_model(tmp_path, monkeypatch):
    monkeypatch.delenv("MEANING_MODEL", raising=False)
    video = tmp_path / "talk.mp4"
    video.write_bytes(b"x")
    lines = [{"start": n * 2.0, "end": n * 2 + 1.5, "text": f"Line {n}."} for n in range(3)]
    result = {"title": "Talk", "transcript": "x", "segments": lines, "video_path": str(video)}
    monkeypatch.setattr(server, "resolve_source", lambda source: source)
    monkeypatch.setattr(server, "run_pipeline", lambda *args, **options: dict(result))
    info = {"seconds": 6.0, "width": 640, "height": 360}
    monkeypatch.setattr(server, "media_info", lambda path: info)
    monkeypatch.setattr(server, "frame_rate", lambda path: Fraction(25))
    found = [[0, 1, None]]

    def in_video(path, segments, report):
        if not found:
            raise RuntimeError("no sound")
        return found.pop()

    monkeypatch.setattr(server.voices, "in_video", in_video)
    app = server.create_app(data_dir=tmp_path / "data", vector_dir=tmp_path / "vectors")
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        for expected in ([0, 1, None], ["-", "-", "-"]):
            job = client.post("/api/process", json={"source": "talk.mp4"}).json()["job_id"]
            done = wait_for_job(client, job)
            assert done["status"] == "done", done
            project = client.get(f"/api/projects/{done['project_id']}").json()
            assert [line.get("speaker", "-") for line in project["segments"]] == expected
