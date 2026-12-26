"""Unit tests for utils/audio_processor.py."""

import os
import subprocess
import wave
from array import array
from unittest.mock import patch

import pytest

from utils.audio_processor import (
    AUDIO_ONLY_EXTS,
    DOWNLOAD_DIR,
    chunk_audio_with_offsets,
    convert_to_wav,
    process_input,
)
from utils.ffmpeg import MediaError, ffmpeg_path


def test_audio_only_extensions():
    """Verify that common audio extensions are properly categorized."""
    assert ".mp3" in AUDIO_ONLY_EXTS
    assert ".wav" in AUDIO_ONLY_EXTS
    assert ".m4a" in AUDIO_ONLY_EXTS
    assert ".aac" in AUDIO_ONLY_EXTS
    assert ".flac" in AUDIO_ONLY_EXTS
    assert ".mp4" not in AUDIO_ONLY_EXTS
    assert ".mov" not in AUDIO_ONLY_EXTS


def test_download_dir_exists():
    """Verify that DOWNLOAD_DIR is created and valid."""
    assert os.path.exists(DOWNLOAD_DIR)
    assert isinstance(DOWNLOAD_DIR, str)


def test_convert_to_wav_missing_file():
    """Verify FileNotFoundError when input file does not exist."""
    try:
        convert_to_wav("non_existent_file_12345.mp4")
        raise AssertionError("Expected FileNotFoundError")
    except FileNotFoundError:
        pass


def make_wav(path, seconds, rate=16000):
    """Each frame holds its own second number, so a wrong cut is easy to see."""
    samples = array("h", [second for second in range(seconds) for _ in range(rate)])
    with wave.open(str(path), "wb") as target:
        target.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        target.writeframes(samples.tobytes())


def read_samples(path):
    with wave.open(str(path), "rb") as source:
        return array("h", source.readframes(source.getnframes()))


def test_chunks_are_exact_and_lose_nothing(tmp_path):
    source = tmp_path / "talk.wav"
    make_wav(source, 150, rate=100)
    chunks = chunk_audio_with_offsets(str(source), chunk_minutes=1)
    assert [chunk["offset"] for chunk in chunks] == [0.0, 60.0, 120.0]
    assert [read_samples(chunk["path"])[0] for chunk in chunks] == [0, 60, 120]
    joined = array("h")
    for chunk in chunks:
        joined.extend(read_samples(chunk["path"]))
    assert joined == read_samples(source)


def test_convert_makes_16khz_mono_and_refreshes_when_the_source_changes(tmp_path):
    video = tmp_path / "it's a talk.mp4"
    command = [ffmpeg_path(), "-v", "error", "-y", "-f", "lavfi", "-i", "color=s=64x64:r=5"]

    def make_video(seconds):
        subprocess.run(
            [*command, "-f", "lavfi", "-i", "sine=440", "-t", str(seconds), str(video)], check=True
        )

    make_video(2)
    output = convert_to_wav(str(video))
    with wave.open(output, "rb") as audio:
        assert (audio.getnchannels(), audio.getframerate(), audio.getsampwidth()) == (1, 16000, 2)
        assert audio.getnframes() / 16000 == pytest.approx(2, abs=0.1)
    make_video(3)
    later = os.path.getmtime(output) + 5
    os.utime(video, (later, later))
    with wave.open(convert_to_wav(str(video)), "rb") as audio:
        assert audio.getnframes() / 16000 == pytest.approx(3, abs=0.1)


def test_video_without_sound_gives_a_clear_error(tmp_path):
    video = tmp_path / "silent.mp4"
    subprocess.run(
        [ffmpeg_path(), "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:r=5", "-t", "1"]
        + [str(video)],
        check=True,
    )
    with pytest.raises(MediaError, match="sound track"):
        convert_to_wav(str(video))
    assert [path.name for path in tmp_path.iterdir()] == ["silent.mp4"]


@patch("utils.audio_processor.download_youtube_video")
@patch("utils.audio_processor.convert_to_wav")
@patch("utils.audio_processor.chunk_audio_with_offsets")
def test_process_input_youtube_url(mock_chunk, mock_convert, mock_download):
    """Verify handling of YouTube URLs."""
    mock_download.return_value = "downloads/sample.mp4"
    mock_convert.return_value = "downloads/sample_converted.wav"
    mock_chunk.return_value = [{"path": "chunk_0.wav", "offset": 0.0}]

    res = process_input("https://youtu.be/sample123")

    assert res["video_path"] == "downloads/sample.mp4"
    assert len(res["wav_chunks"]) == 1
    mock_download.assert_called_once_with("https://youtu.be/sample123", {})
