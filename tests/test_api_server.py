"""Integration and unit tests for server.py Starlette REST API endpoints."""

import pytest
from starlette.testclient import TestClient

from server import clean_pdf_text, create_app


@pytest.fixture
def client(tmp_path):
    app = create_app(data_dir=tmp_path / "data", vector_dir=tmp_path / "vector_db")
    with TestClient(app, base_url="http://127.0.0.1:8000") as test_client:
        yield test_client


def test_clean_pdf_text():
    """Verify clean_pdf_text escapes XML entities and formats line breaks."""
    assert clean_pdf_text(None) == ""
    assert clean_pdf_text("a & b < c > d\ne") == "a &amp; b &lt; c &gt; d<br/>e"


def test_api_health(client):
    """Verify health endpoint response structure."""
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert "model" in data
    assert "has_active_video" not in data


def test_api_process_missing_source(client):
    """Verify validation error when no source is supplied."""
    response = client.post("/api/process", json={})
    assert response.status_code == 400
    assert "error" in response.json()


def test_api_chat_missing_project(client):
    """Verify chat returns 404 when the project does not exist."""
    response = client.post("/api/projects/abc123/chat", json={"question": "Summarize this"})
    assert response.status_code == 404
    assert "error" in response.json()


def test_api_reel_missing_project(client):
    """Verify reel generation returns 404 when the project does not exist."""
    response = client.post("/api/projects/abc123/reel", json={"request": "2 min reel"})
    assert response.status_code == 404
    assert "error" in response.json()


def test_api_download_endpoints(client, sample_pipeline_result):
    """Verify download endpoints for various formats."""
    store = client.app.state.store
    stored = {
        "title": sample_pipeline_result["title"],
        "subtitle": sample_pipeline_result["subtitle"],
        "summary": sample_pipeline_result["summary"],
        "action_items": sample_pipeline_result["action_items"],
        "key_decisions": sample_pipeline_result["key_decisions"],
        "open_questions": sample_pipeline_result["open_questions"],
        "transcript": sample_pipeline_result["transcript"],
        "segments": sample_pipeline_result["segments"],
        "chat_history": [],
        "clips": [],
        "media": None,
    }
    project_id = store.create_project("Demo", None, stored, None)

    res_summary = client.get(f"/api/projects/{project_id}/download/summary")
    assert res_summary.status_code == 200
    assert "Overview" in res_summary.text

    res_trans = client.get(f"/api/projects/{project_id}/download/transcript")
    assert res_trans.status_code == 200
    assert "Welcome to Relent AI" in res_trans.text

    res_md = client.get(f"/api/projects/{project_id}/download/markdown")
    assert res_md.status_code == 200
    assert "# Relent AI Launch & Demo" in res_md.text

    res_pdf = client.get(f"/api/projects/{project_id}/download/pdf")
    assert res_pdf.status_code == 200
    assert res_pdf.headers["content-type"] == "application/pdf"

    res_unknown = client.get(f"/api/projects/{project_id}/download/unknown_format")
    assert res_unknown.status_code == 400


def test_api_serve_media_forbidden_and_not_found(client):
    """Verify security forbidden and not found handlers on media endpoint."""
    res_forbidden = client.get("/api/media/forbidden_folder/test.mp4")
    assert res_forbidden.status_code == 403

    res_not_found = client.get("/api/media/downloads/non_existent_file_999.mp4")
    assert res_not_found.status_code == 404
