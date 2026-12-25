"""Unit tests for core/video_clipper.py."""

import os
import shutil
import subprocess
from unittest.mock import MagicMock, patch

import pytest

from core.video_clipper import (
    CLIP_DIR,
    REEL_DIR,
    _concat_clips,
    _cut_clip,
    _merge_padded_ranges,
    build_reel,
    get_ffmpeg_path,
)


def test_clipper_directories_exist():
    """Verify clips and reels directories are configured and valid."""
    assert os.path.exists(CLIP_DIR)
    assert os.path.exists(REEL_DIR)


def test_get_ffmpeg_path():
    """Verify that get_ffmpeg_path resolves a non-empty string path."""
    path = get_ffmpeg_path()
    assert isinstance(path, str)
    assert len(path) > 0


def test_build_reel_missing_video():
    """Verify FileNotFoundError when source video does not exist."""
    try:
        build_reel("non_existent_video_path.mp4", [{"start": 0, "end": 10}])
        raise AssertionError("Expected FileNotFoundError")
    except FileNotFoundError:
        pass


def test_build_reel_empty_segments():
    """Verify ValueError when selected segments list is empty."""
    # Use existing directory or test with dummy path
    with patch("os.path.exists", return_value=True):
        try:
            build_reel("fake_video.mp4", [])
            raise AssertionError("Expected ValueError")
        except ValueError:
            pass


@patch("subprocess.run")
def test_cut_clip_mock(mock_subprocess):
    """Verify _cut_clip builds expected ffmpeg command."""
    mock_subprocess.return_value = MagicMock(returncode=0)

    _cut_clip("input.mp4", start=10.0, end=25.0, out_path="out.mp4")

    mock_subprocess.assert_called_once()
    args, kwargs = mock_subprocess.call_args
    cmd = args[0]
    assert "-ss" in cmd
    assert "-i" in cmd
    assert "input.mp4" in cmd
    assert "out.mp4" in cmd


@patch("subprocess.run")
def test_concat_clips_mock(mock_subprocess):
    """Verify _concat_clips builds concat demuxer command."""
    mock_subprocess.return_value = MagicMock(returncode=0)

    _concat_clips(["clip1.mp4", "clip2.mp4"], out_path="final_reel.mp4")

    mock_subprocess.assert_called_once()
    args, kwargs = mock_subprocess.call_args
    cmd = args[0]
    assert "-f" in cmd
    assert "concat" in cmd
    assert "final_reel.mp4" in cmd


@pytest.mark.parametrize(
    ("spans", "expected"),
    [
        ([(10, 15), (15, 20), (20, 25), (25, 30)], [(9.85, 30.15)]),
        ([(10, 15), (15.2, 20)], [(9.85, 20.15)]),
        ([(10, 15), (16, 20)], [(9.85, 15.15), (15.85, 20.15)]),
        ([(10, 20), (12, 14)], [(9.85, 20.15)]),
        ([(0, 5)], [(0.0, 5.15)]),
    ],
)
def test_merge_padded_ranges(spans, expected):
    ranges = _merge_padded_ranges([{"start": s, "end": e} for s, e in spans])
    assert [pytest.approx(r) for r in expected] == ranges


def _duration(path):
    command = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0"]
    return float(subprocess.check_output([*command, str(path)], text=True))


@pytest.mark.parametrize(("starts", "expected"), [((10, 15, 20, 25), 20.3), ((5, 15, 25), 15.9)])
def test_reel_does_not_repeat_source_time(tmp_path, monkeypatch, starts, expected):
    if not all(shutil.which(binary) for binary in ("ffmpeg", "ffprobe")):
        pytest.skip("FFmpeg and FFprobe are required")
    monkeypatch.setattr("core.video_clipper.CLIP_DIR", str(tmp_path))
    monkeypatch.setattr("core.video_clipper.REEL_DIR", str(tmp_path))
    source = tmp_path / "source.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=30"]
        + ["-f", "lavfi", "-i", "sine=440", "-t", "40", "-c:v", "libx264", "-c:a", "aac"]
        + [str(source)],
        check=True,
    )
    reel = build_reel(str(source), [{"start": s, "end": s + 5} for s in starts])
    assert _duration(reel) == pytest.approx(expected, abs=0.15)
