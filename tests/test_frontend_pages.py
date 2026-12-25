"""The server serves the two built pages and returns timed transcript lines."""

import pytest
from starlette.testclient import TestClient

import server


@pytest.fixture
def site(tmp_path, monkeypatch):
    for name in ("index.html", "app.html", "robots.txt", "secret.txt"):
        (tmp_path / name).write_text(name, encoding="utf-8")
    (tmp_path / "assets").mkdir()
    monkeypatch.setattr(server, "FRONTEND_DIST", tmp_path)
    app = server.Starlette(
        routes=[server.Route(path, server.frontend_file) for path in server.FRONTEND_FILES]
    )
    return TestClient(app)


@pytest.mark.parametrize(
    ("path", "file"),
    [
        ("/", "index.html"),
        ("/app", "app.html"),
        ("/app.html", "app.html"),
        ("/robots.txt", "robots.txt"),
    ],
)
def test_pages_are_served(site, path, file):
    response = site.get(path)
    assert response.status_code == 200
    assert response.text == file


def test_a_missing_or_unlisted_file_is_not_served(site):
    assert site.get("/sitemap.xml").status_code == 404
    assert site.get("/secret.txt").status_code == 404


def test_process_returns_timed_lines(monkeypatch):
    line = {"id": 0, "start": 1.0, "end": 2.5, "text": "Hello."}
    monkeypatch.setattr(server, "resolve_source", lambda source: source)
    monkeypatch.setattr(
        server, "run_pipeline", lambda source: {"segments": [line], "transcript": "Hello."}
    )
    client = TestClient(server.app, base_url="http://127.0.0.1:8000")
    data = client.post("/api/process", json={"source": "talk.mp4"}).json()
    assert data["segments"] == [{"start": 1.0, "end": 2.5, "text": "Hello."}]
