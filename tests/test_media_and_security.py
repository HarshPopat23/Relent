"""Uploads, source playback, and the local-only boundary of the API."""

from pathlib import Path

import pytest
from starlette.testclient import TestClient

import server


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "DOWNLOAD_DIR", str(tmp_path))
    monkeypatch.setattr(
        server,
        "run_pipeline",
        lambda source, language: {
            "video_path": None if source.endswith(".mp3") else source,
            "segments": [],
        },
    )
    monkeypatch.setattr(server, "session_state", dict.fromkeys(server.session_state))
    with TestClient(server.app, base_url="http://127.0.0.1:8000") as test_client:
        yield test_client


def upload(client, name="../../lesson.MP4", content=b"0123456789"):
    return client.post("/api/process", files={"file": (name, content, "video/mp4")})


def test_uploaded_video_plays_back_and_supports_seeking(client, tmp_path):
    response = upload(client)
    assert response.status_code == 200, response.text
    url = response.json()["video_url"]
    assert client.get(url).content == b"0123456789"
    part = client.get(url, headers={"Range": "bytes=2-4"})
    assert (part.status_code, part.content) == (206, b"234")
    assert part.headers["content-type"] == "video/mp4"
    [saved] = tmp_path.iterdir()
    assert saved.name.startswith("upload_") and saved.suffix == ".mp4"


def test_only_the_active_source_is_served(client):
    first = upload(client).json()["video_url"]
    second = upload(client, content=b"new").json()["video_url"]
    assert client.get(first).status_code == 404
    assert client.get(second).content == b"new"


def test_audio_upload_has_no_player(client):
    assert upload(client, name="talk.mp3").json()["video_url"] is None


def test_unsupported_upload_is_rejected_and_not_saved(client, tmp_path):
    assert upload(client, name="playlist.m3u8").status_code == 400
    assert not list(Path(tmp_path).iterdir())
