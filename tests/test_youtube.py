"""YouTube link validation and download failures."""

import os

import pytest
import yt_dlp

from utils import audio_processor
from utils.youtube import youtube_url

VIDEO = "https://www.youtube.com/watch?v=abcdefghijk"


@pytest.mark.parametrize(
    "url",
    [
        "https://youtu.be/abcdefghijk?t=45",
        VIDEO + "&list=playlist",
        "https://m.youtube.com/shorts/abcdefghijk",
    ],
)
def test_accepts_one_youtube_video(url):
    assert youtube_url(url) == VIDEO


@pytest.mark.parametrize(
    "url",
    [
        "https://youtube.com.example/watch?v=abcdefghijk",
        "https://youtube.com@127.0.0.1/watch?v=abcdefghijk",
        "https://www.youtube.com/playlist?list=foo",
        "file:///some/video.mp4",
    ],
)
def test_rejects_other_sources(url):
    with pytest.raises(ValueError):
        youtube_url(url)


@pytest.fixture
def downloader(tmp_path, monkeypatch):
    """Replace yt-dlp with a fake whose result each test controls."""
    state = {"content": b"video", "info": {"id": "abcdefghijk"}, "error": None, "options": None}

    class FakeYoutubeDL:
        def __init__(self, options):
            state["options"] = options

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def extract_info(self, url, download):
            if state["error"]:
                raise state["error"]
            rejected = state["options"]["match_filter"](state["info"], incomplete=False)
            if state["content"] is not None and not rejected:
                (tmp_path / "abcdefghijk.mp4").write_bytes(state["content"])
            return state["info"]

        def prepare_filename(self, info):
            return str(tmp_path / "abcdefghijk.webm")

    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYoutubeDL)
    monkeypatch.setattr(audio_processor, "DOWNLOAD_DIR", str(tmp_path))
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    return state


def test_download_returns_the_merged_mp4(downloader):
    path = audio_processor.download_youtube_video(VIDEO)
    assert os.path.basename(path) == "abcdefghijk.mp4"
    assert "node" in downloader["options"]["js_runtimes"]
    first = downloader["options"]["format"].split("/")[0]
    assert "height<=1080" in first and "avc1" in first
    assert "compat_opts" not in downloader["options"]


def test_download_uses_a_configured_certificate(downloader, monkeypatch):
    monkeypatch.setenv("SSL_CERT_FILE", "ca.pem")
    audio_processor.download_youtube_video(VIDEO)
    assert "no-certifi" in downloader["options"]["compat_opts"]
    assert not downloader["options"].get("nocheckcertificate")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"info": {"id": "abcdefghijk", "is_live": True}}, "finished video"),
        ({"content": b"\n<!DOCTYPE HTML><title>Blocked</title>"}, "web page"),
        ({"content": None}, "did not return"),
        ({"error": yt_dlp.utils.DownloadError("private")}, "download failed"),
        (
            {"error": yt_dlp.utils.DownloadError("Sign in to confirm you\u2019re not a bot")},
            "Use the video file instead",
        ),
        ({"error": yt_dlp.utils.DownloadError("HTTP Error 429: Too Many Requests")}, "blocking"),
    ],
)
def test_download_failures_are_explained(downloader, tmp_path, change, message):
    downloader.update(change)
    with pytest.raises(audio_processor.VideoDownloadError, match=message):
        audio_processor.download_youtube_video(VIDEO)
    assert not list(tmp_path.iterdir())
