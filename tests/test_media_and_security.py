"""Uploads, source playback, and the local-only boundary of the API."""

import time
from pathlib import Path

import pytest
from starlette.testclient import TestClient

import server


def wait_for_job(client, job_id, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in {"done", "failed", "cancelled"}:
            return job
        time.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not finish in time.")


@pytest.fixture
def client(tmp_path, monkeypatch):
    downloads = tmp_path / "downloads"
    downloads.mkdir()
    monkeypatch.setattr(server, "DOWNLOAD_DIR", str(downloads))
    monkeypatch.setattr(
        server,
        "run_pipeline",
        lambda source, report=None, project_id="cli": {
            "title": "Sample",
            "video_path": None if source.endswith(".mp3") else source,
            "segments": [],
            "transcript": "",
        },
    )
    app = server.create_app(data_dir=tmp_path / "data", vector_dir=tmp_path / "vector_db")
    with TestClient(app, base_url="http://127.0.0.1:8000") as test_client:
        test_client.downloads_dir = downloads
        yield test_client


def upload(client, name="../../lesson.MP4", content=b"0123456789"):
    return client.post("/api/process", files={"file": (name, content, "video/mp4")})


def test_uploaded_video_plays_back_and_supports_seeking(client):
    response = upload(client)
    assert response.status_code == 202, response.text
    job = wait_for_job(client, response.json()["job_id"])
    assert job["status"] == "done", job
    project = client.get(f"/api/projects/{job['result']['project_id']}").json()
    url = project["video_url"]
    assert client.get(url).content == b"0123456789"
    part = client.get(url, headers={"Range": "bytes=2-4"})
    assert (part.status_code, part.content) == (206, b"234")
    assert part.headers["content-type"] == "video/mp4"
    [saved] = client.downloads_dir.iterdir()
    assert saved.name.startswith("upload_") and saved.suffix == ".mp4"


def test_both_saved_projects_keep_their_own_video_playback(client):
    job1 = wait_for_job(client, upload(client, content=b"first").json()["job_id"])
    job2 = wait_for_job(client, upload(client, content=b"second").json()["job_id"])
    url1 = client.get(f"/api/projects/{job1['result']['project_id']}").json()["video_url"]
    url2 = client.get(f"/api/projects/{job2['result']['project_id']}").json()["video_url"]
    assert client.get(url1).content == b"first"
    assert client.get(url2).content == b"second"


def test_audio_upload_has_no_player(client):
    job = wait_for_job(client, upload(client, name="talk.mp3").json()["job_id"])
    project = client.get(f"/api/projects/{job['result']['project_id']}").json()
    assert project["video_url"] is None


def test_unsupported_upload_is_rejected_and_not_saved(client):
    assert upload(client, name="playlist.m3u8").status_code == 400
    assert not list(Path(client.downloads_dir).iterdir())


@pytest.fixture
def media_root(tmp_path, monkeypatch):
    root = tmp_path / "library"
    root.mkdir()
    (root / "lesson.mp4").write_bytes(b"video")
    (root / "notes.txt").write_text("private")
    (tmp_path / "outside.mp4").write_bytes(b"outside")
    monkeypatch.setenv("RELENT_MEDIA_ROOT", str(root))
    return root


def test_local_files_are_limited_to_the_media_folder(client, media_root):
    def process(source):
        return client.post("/api/process", json={"source": str(source)}).status_code

    assert process("lesson.mp4") == 202
    assert process(media_root / "lesson.mp4") == 202
    for blocked in (
        media_root.parent / "outside.mp4",
        "../outside.mp4",
        "notes.txt",
        "missing.mp4",
        "/etc/passwd",
        "\\\\server\\share\\lesson.mp4",
        "//server/share/lesson.mp4",
    ):
        assert process(blocked) == 400, blocked


def test_only_youtube_links_are_downloaded(client):
    def process(source):
        return client.post("/api/process", json={"source": source}).status_code

    assert process("https://youtu.be/abcdefghijk") == 202
    assert process("http://127.0.0.1:11434/api/tags") == 400
    assert process("https://example.com/video.mp4") == 400


@pytest.mark.parametrize("origin", ["https://evil.example", "null"])
@pytest.mark.parametrize("content_type", ["application/json", "text/plain"])
def test_other_websites_cannot_start_work(client, monkeypatch, origin, content_type):
    monkeypatch.setattr(
        server, "run_pipeline", lambda *a, **k: pytest.fail("pipeline must not run")
    )
    response = client.post(
        "/api/process",
        content='{"source": "https://youtu.be/abcdefghijk"}',
        headers={"Origin": origin, "Content-Type": content_type},
    )
    assert response.status_code == 403
    assert "access-control-allow-origin" not in response.headers


def test_rebound_host_names_are_rejected(client):
    assert client.get("/api/health", headers={"Host": "evil.example"}).status_code == 403


@pytest.mark.parametrize("origin", ["http://127.0.0.1:5173", "http://localhost:8000"])
def test_the_local_frontend_is_allowed(client, origin):
    assert client.get("/api/health", headers={"Origin": origin}).status_code == 200


@pytest.mark.parametrize("name", ["..%2Fserver.py", "..%5Cserver.py", "%2e%2e", "."])
def test_media_route_cannot_leave_its_folder(client, name):
    assert client.get(f"/api/media/downloads/{name}").status_code in {403, 404}


def test_debug_is_off_by_default():
    assert server.app.debug is False


def test_oversized_upload_is_refused_before_it_is_stored(client, monkeypatch):
    monkeypatch.setattr(server, "MAX_UPLOAD_MB", 0)
    response = upload(client)
    assert response.status_code == 413
    assert "limit" in response.json()["error"]
    assert not list(client.downloads_dir.iterdir())


def test_upload_page_accepts_the_same_files_as_the_server():
    page = Path("frontend/src/components/InputStation.jsx").read_text(encoding="utf-8")
    listed = page.split("ACCEPTED_EXTENSIONS = [", 1)[1].split("]", 1)[0]
    extensions = {item.strip().strip("'") for item in listed.split(",") if item.strip()}
    assert extensions == set(server.VIDEO_MEDIA_TYPES) | server.AUDIO_ONLY_EXTS
