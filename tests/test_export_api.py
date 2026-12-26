"""Tests for FCP7 XML export, SRT export, pre-export checks, and editing copies."""

import subprocess
import time
from fractions import Fraction
from xml.etree import ElementTree as ET

import pytest
from starlette.testclient import TestClient

import server
from core.timeline import new_timeline, total_frames
from core.timeline_export import file_url, to_xml
from utils.ffmpeg import ffmpeg_path


def wait_for_job(client, job_id, timeout=30.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in {"done", "failed", "cancelled"}:
            return job
        time.sleep(0.1)
    raise AssertionError(f"Job {job_id} did not finish in time.")


def test_otio_fcp_xml_roundtrip_2997_out_of_order():
    otio = pytest.importorskip("opentimelineio")
    try:
        otio.adapters.from_name("fcp_xml")
    except Exception:
        pytest.skip("otio-fcp-adapter not installed")

    tl = {
        "rate": "30000/1001",
        "length": 1000,
        "next_id": 5,
        "clips": [
            {"id": 3, "in": 600, "out": 720},
            {"id": 1, "in": 0, "out": 90},
            {"id": 4, "in": 800, "out": 950},
            {"id": 2, "in": 200, "out": 310},
        ],
        "captions": False,
        "shape": "source",
        "crop_x": None,
    }
    xml_bytes = to_xml(
        "OTIO Roundtrip",
        tl,
        {"path": r"D:\Videos\talk.mp4", "width": 1920, "height": 1080, "channels": 2},
    )
    parsed = otio.adapters.read_from_string(xml_bytes.decode("utf-8"), adapter_name="fcp_xml")
    video_tracks = parsed.video_tracks()
    clips = [item for item in video_tracks[0] if isinstance(item, otio.schema.Clip)]
    assert len(clips) == 4
    expected_total = total_frames(tl)
    actual_total = 0
    for expected, clip in zip(tl["clips"], clips, strict=True):
        src_range = clip.source_range
        start_val = round(src_range.start_time.value)
        dur_val = round(src_range.duration.value)
        assert start_val == expected["in"]
        assert dur_val == expected["out"] - expected["in"]
        actual_total += dur_val
    assert actual_total == expected_total


def test_special_project_name_produces_valid_xml_and_safe_filename(tmp_path):
    weird_name = '../My <Clip> & "Quote" ગુજરાતી'
    tl = new_timeline(Fraction(25, 1), 4.0)
    xml_bytes = to_xml(
        weird_name,
        tl,
        {"path": r"D:\Videos\sample.mp4", "width": 1280, "height": 720, "channels": 2},
    )
    root = ET.fromstring(xml_bytes)
    assert root.findtext(".//sequence/name") == weird_name

    disposition = server._content_disposition(weird_name, ".xml")
    assert ".." not in disposition
    assert "filename*=" in disposition
    ascii_part = disposition.split('filename="', 1)[1].split('"', 1)[0]
    assert len(ascii_part) <= 84  # 80 chars + ".xml"
    assert "<" not in ascii_part and "&" not in ascii_part and '"' not in ascii_part


def test_windows_path_with_special_chars_is_encoded():
    url = file_url(r"D:\My Videos\part #1 100%'s.mp4")
    assert url.startswith("file://localhost/D%3a/")
    assert "%20" in url
    assert "%23" in url
    assert "%25" in url
    assert "%27" in url


def test_video_without_sound_has_no_audio_track():
    tl = new_timeline(Fraction(25, 1), 4.0)
    xml_bytes = to_xml(
        "Silent",
        tl,
        {"path": r"D:\Videos\silent.mp4", "width": 1280, "height": 720, "channels": 0},
    )
    root = ET.fromstring(xml_bytes)
    assert root.find(".//sequence/media/audio") is None
    assert root.find(".//sequence/media/video") is not None


def test_missing_video_returns_409(tmp_path):
    app = server.create_app(data_dir=tmp_path / "data", vector_dir=tmp_path / "vector_db")
    pid = app.state.store.create_project(
        "Missing",
        str(tmp_path / "gone.mp4"),
        {"title": "Missing", "transcript": "", "segments": [], "clips": []},
        new_timeline(Fraction(25, 1), 2.0),
    )
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        for ep in ("timeline.xml", "check"):
            res = client.get(f"/api/projects/{pid}/export/{ep}")
            assert res.status_code == 409
            assert "moved or deleted" in res.json()["error"].lower()


def test_editing_copy_matches_timeline_frame_count(tmp_path, monkeypatch):
    downloads = tmp_path / "downloads"
    downloads.mkdir()
    src = tmp_path / "src.mp4"
    # Create a real 2-second 25fps test video (50 frames) with FFmpeg.
    subprocess.run(
        [
            ffmpeg_path(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=size=320x240:rate=25:duration=2",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=48000:cl=stereo",
            "-shortest",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(src),
        ],
        check=True,
    )
    monkeypatch.setattr(server, "DOWNLOAD_DIR", str(downloads))
    tl = new_timeline(Fraction(25, 1), 2.0)
    app = server.create_app(data_dir=tmp_path / "data", vector_dir=tmp_path / "vector_db")
    pid = app.state.store.create_project(
        "Copy test",
        str(src),
        {"title": "Copy test", "transcript": "", "segments": [], "clips": []},
        tl,
    )
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        res = client.post(f"/api/projects/{pid}/export/editing-copy")
        assert res.status_code == 202
        done = wait_for_job(client, res.json()["job_id"])
        assert done["status"] == "done", done

        proj = app.state.store.project(pid)
        copy_path = proj["result"]["editing_copy_path"]
        count = int(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-count_frames",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=nb_read_frames",
                    "-of",
                    "csv=p=0",
                    copy_path,
                ]
            )
            .decode()
            .strip()
        )
        assert abs(count - tl["length"]) <= 1
        assert src.is_file()
