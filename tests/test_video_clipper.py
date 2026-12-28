"""Unit tests for core/video_clipper.py."""

import os
import shutil
import subprocess
from fractions import Fraction
from unittest.mock import MagicMock, patch

import pytest

from core import video_clipper
from core.video_clipper import (
    CLIP_DIR,
    REEL_DIR,
    _concat_clips,
    _cut_clip,
    _merge_padded_ranges,
    build_reel,
)
from utils.ffmpeg import MediaError


def test_clipper_directories_exist():
    """Verify clips and reels directories are configured and valid."""
    assert os.path.exists(CLIP_DIR)
    assert os.path.exists(REEL_DIR)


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
    mock_subprocess.return_value = MagicMock(returncode=0, stderr=b"")

    _cut_clip("input.mp4", 10.0, 25.0, "out.mp4", video_clipper.CPU_ENCODER, Fraction(25))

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


@pytest.mark.parametrize(
    ("numbers", "pause", "joined"),
    [((4, 5), 1.8, True), ((4, 5), 3.0, False), ((4, 6), 1.0, False)],
)
def test_only_lines_that_follow_each_other_keep_their_pause(numbers, pause, joined):
    before = {"start": 10.0, "end": 15.0, "line": numbers[0]}
    after = {"start": 15.0 + pause, "end": 20.0 + pause, "line": numbers[1]}
    assert (len(_merge_padded_ranges([before, after])) == 1) is joined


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


@pytest.fixture
def reel_source(tmp_path, monkeypatch):
    if not all(shutil.which(binary) for binary in ("ffmpeg", "ffprobe")):
        pytest.skip("FFmpeg and FFprobe are required")
    clips = tmp_path / "clips"
    clips.mkdir()
    monkeypatch.setattr(video_clipper, "CLIP_DIR", str(clips))
    monkeypatch.setattr(video_clipper, "REEL_DIR", str(tmp_path))
    source = tmp_path / "source.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=30", "-t", "6"]
        + ["-c:v", "libx264", str(source)],
        check=True,
    )
    return source


def test_failed_gpu_render_starts_again_on_the_cpu(reel_source, monkeypatch):
    broken_gpu = ["-c:v", "no_such_encoder"]
    monkeypatch.setenv("VIDEO_ENCODER", "auto")
    monkeypatch.setattr(video_clipper, "NVENC_ENCODER", broken_gpu)
    monkeypatch.setattr(video_clipper, "_nvenc_works", lambda: True)
    reel = build_reel(str(reel_source), [{"start": 1, "end": 2}, {"start": 4, "end": 5}])
    assert _duration(reel) == pytest.approx(2.6, abs=0.15)
    assert not os.listdir(video_clipper.CLIP_DIR)

    monkeypatch.setenv("VIDEO_ENCODER", "nvenc")
    with pytest.raises(MediaError, match="Could not cut"):
        build_reel(str(reel_source), [{"start": 1, "end": 2}])
    assert not os.listdir(video_clipper.CLIP_DIR)


@pytest.mark.parametrize(
    ("setting", "gpu", "expected"),
    [
        ("auto", True, "h264_nvenc"),
        ("auto", False, "libx264"),
        ("cpu", True, "libx264"),
        ("", False, "libx264"),
    ],
)
def test_encoder_choice(monkeypatch, setting, gpu, expected):
    monkeypatch.setenv("VIDEO_ENCODER", setting)
    monkeypatch.setattr(video_clipper, "_nvenc_works", lambda: gpu)
    assert expected in video_clipper._encoder()


def test_unusable_encoder_settings_are_explained(monkeypatch):
    monkeypatch.setattr(video_clipper, "_nvenc_works", lambda: False)
    monkeypatch.setenv("VIDEO_ENCODER", "nvenc")
    with pytest.raises(MediaError, match="driver"):
        video_clipper._encoder()
    monkeypatch.setenv("VIDEO_ENCODER", "fast")
    with pytest.raises(MediaError, match="auto, cpu or nvenc"):
        video_clipper._encoder()


@pytest.mark.parametrize("rate", ["24000/1001", "25", "30000/1001", "50", "60"])
def test_joins_have_no_freeze_wherever_the_cut_falls(reel_source_dir, rate):
    source = reel_source_dir / "source.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s=160x90:r={rate}"]
        + ["-f", "lavfi", "-i", "sine=440", "-t", "30", "-c:v", "libx264", "-c:a", "aac"]
        + [str(source)],
        check=True,
    )
    starts = [1.003, 4.517, 8.071, 12.339, 16.683, 21.127]
    reel = build_reel(str(source), [{"start": s, "end": s + 1.337} for s in starts])
    for stream, longest in (("v", 1.4 / float(Fraction(rate))), ("a", 0.03)):
        listing = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", stream]
            + ["-show_entries", "packet=pts_time", "-of", "csv=p=0", reel],
            text=True,
        )
        times = sorted(float(line.split(",")[0]) for line in listing.split())
        assert max(b - a for a, b in zip(times, times[1:], strict=False)) < longest


@pytest.fixture
def reel_source_dir(tmp_path, monkeypatch):
    if not all(shutil.which(binary) for binary in ("ffmpeg", "ffprobe")):
        pytest.skip("FFmpeg and FFprobe are required")
    monkeypatch.setattr("core.video_clipper.CLIP_DIR", str(tmp_path))
    monkeypatch.setattr("core.video_clipper.REEL_DIR", str(tmp_path))
    monkeypatch.setenv("VIDEO_ENCODER", "cpu")
    return tmp_path


def test_a_video_that_cannot_be_read_is_read_another_way(tmp_path, monkeypatch):
    """A 4K AV1 video on a computer with little free memory fails in the same way."""
    from utils import ffmpeg

    video = str(tmp_path / "v.mp4")
    source = ["-f", "lavfi", "-i", "testsrc=s=320x180:r=25:d=2", "-pix_fmt", "yuv420p", video]
    ffmpeg.run_ffmpeg(source, "x")
    # The decoder for another format cannot read this H.264 video.
    wrong = ["-c:v", "mpeg2video"]
    monkeypatch.setattr(ffmpeg, "READ_WAYS", [wrong, ["-c:v", "not_there"], []])
    monkeypatch.setattr(ffmpeg, "_way_that_works", {})
    out = str(tmp_path / "clip.mov")
    _cut_clip(video, 0.5, 1.5, out, video_clipper.CPU_ENCODER, Fraction(25))
    assert abs(ffmpeg.media_info(out)["seconds"] - 1) < 0.05
    # The next piece starts with the way that worked.
    assert list(ffmpeg._way_that_works.values()) == [2] and ffmpeg._ways(video)[0] == 2

    from core import vision

    monkeypatch.setattr(ffmpeg, "_way_that_works", {})
    pictures = list(vision._pictures(video, 0, Fraction(25), 50, "scale=32:18", (32, 18)))
    assert len(pictures) == 50

    monkeypatch.setattr(ffmpeg, "READ_WAYS", [wrong])
    monkeypatch.setattr(ffmpeg, "_way_that_works", {})
    with pytest.raises(ffmpeg.MediaError, match="1080p MP4 with H.264"):
        _cut_clip(video, 0.5, 1.5, out, video_clipper.CPU_ENCODER, Fraction(25))


def test_padding_stops_at_a_line_that_is_left_out():
    from core.video_clipper import kept_ranges

    lines = [
        {"start": 0.0, "end": 2.0, "text": "Before."},
        {"start": 2.05, "end": 4.0, "text": "Kept."},
        {"start": 4.0, "end": 6.0, "text": "With FreshBox."},
        {"start": 9.0, "end": 10.0, "text": "Also kept."},
    ]
    kept = [{**lines[n], "line": n} for n in (1, 3)]
    assert kept_ranges(kept, lines) == [(2.0, 4.0), (8.85, 10.15)]
    assert kept_ranges(kept)[0][1] > 4.0
