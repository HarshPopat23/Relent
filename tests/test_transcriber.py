"""Unit tests for core/transcriber.py."""

import json
import os
import wave
from unittest.mock import MagicMock, patch

import pytest
from onnx_asr.adapters import TimestampedSegmentResult

from core import transcriber
from core.transcriber import segments_to_text, transcribe_all, transcribe_chunk, unload_transcribers


def test_segments_to_text_concatenation(sample_segments):
    """Verify that segments_to_text correctly merges segment text in order."""
    text = segments_to_text(sample_segments)
    assert "Welcome to Relent AI." in text
    assert "You can also cut AI highlight reels" in text
    assert text.startswith("Welcome to Relent AI.")


def test_segments_to_text_empty():
    """Verify handling of empty segment list."""
    assert segments_to_text([]) == ""


def test_unload_transcribers():
    """Verify that unloading transcribers executes cleanly without errors."""
    unload_transcribers()


def speech(start, end, tokens, ends=True):
    """Build a real onnx-asr result from (token, start, end) rows."""
    return TimestampedSegmentResult(
        start=start,
        end=end,
        text="".join(row[0] for row in tokens).strip(),
        timestamps=[row[1] for row in tokens],
        tokens=[row[0] for row in tokens],
        end_timestamps=[row[2] for row in tokens] if ends else None,
    )


@pytest.fixture
def audio(tmp_path):
    path = tmp_path / "chunk.wav"
    with wave.open(str(path), "wb") as target:
        target.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        target.writeframes(b"\0\0" * 16000)
    return path


def run(audio, results, offset=0.0):
    model = MagicMock()
    model.recognize.return_value = iter(results)
    with patch("core.transcriber.load_model", return_value=model):
        return transcribe_chunk(str(audio), offset)


def test_tokens_become_sentences_with_full_video_times(audio):
    result = speech(
        10.0,
        16.0,
        [
            (" Ac", 0.0, 0.2),
            ("ids", 0.2, 0.5),
            (" donate", 0.6, 1.0),
            (" 3", 1.1, 1.2),
            (".", 1.2, 1.25),
            ("5", 1.25, 1.4),
            (" protons", 1.5, 2.0),
            (".", 2.0, 2.1),
            (" Bases", 2.4, 2.9),
            (" accept", 3.0, 3.4),
        ],
    )
    found = run(audio, [result], offset=600.0)
    assert found[1]["words"] == [[612.4, 612.9, "Bases"], [613.0, 613.4, "accept"]]
    assert [(line["start"], line["end"], line["text"]) for line in found] == [
        (610.0, 612.1, "Acids donate 3.5 protons."),
        (612.4, 613.4, "Bases accept"),
    ]


def test_long_pause_and_long_speech_are_split(audio):
    paused = speech(0.0, 5.0, [(" one", 0.0, 0.4), (" two", 2.0, 2.4)])
    assert [s["text"] for s in run(audio, [paused])] == ["one", "two"]

    steady = speech(0.0, 20.0, [(f" w{i}", i * 0.5, i * 0.5 + 0.5) for i in range(40)])
    segments = run(audio, [steady])
    assert len(segments) == 2
    assert all(s["end"] - s["start"] <= transcriber.MAX_SEGMENT_SECONDS for s in segments)
    assert segments_to_text(segments).split() == [f"w{i}" for i in range(40)]


def test_a_separate_space_token_starts_a_new_word(audio):
    tokens = [(" an", 0.0, 0.2), (" ", 0.2, 0.3), ("ed", 0.3, 0.4), ("ucation", 0.4, 0.9)]
    [segment] = run(audio, [speech(0.0, 1.0, tokens)])
    assert segment["text"] == "an education"


def test_a_short_pause_does_not_split_a_sentence(audio):
    before = speech(0.0, 1.0, [(" When", 0.0, 0.3), (" it", 0.3, 0.5), (" freezes", 0.5, 1.0)])
    after = speech(1.5, 2.6, [(" ice", 0.0, 0.4), (" floats", 0.4, 0.8), (".", 0.8, 0.9)])
    [segment] = run(audio, [before, after])
    assert (segment["start"], segment["end"]) == (0.0, 2.4)
    assert segment["text"] == "When it freezes ice floats."


def test_missing_end_times_stay_inside_the_speech(audio):
    result = speech(1.0, 2.0, [(" Hi", 0.0, None), (" there", 0.9, None)], ends=False)
    [segment] = run(audio, [result])
    assert (segment["start"], segment["end"]) == (1.0, 2.0)


def test_silence_and_empty_audio_give_no_segments(audio, tmp_path):
    assert run(audio, []) == []
    empty = tmp_path / "empty.wav"
    with wave.open(str(empty), "wb") as target:
        target.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
    assert transcribe_chunk(str(empty), 0.0) == []


def test_model_is_loaded_for_the_available_hardware():
    for gpu, quantization in ((False, "int8"), (True, None)):
        providers = ["CPUExecutionProvider"] + (["CUDAExecutionProvider"] if gpu else [])
        transcriber.load_model.cache_clear()
        with (
            patch("onnxruntime.get_available_providers", return_value=providers),
            patch("onnx_asr.load_model") as load,
            patch("onnx_asr.load_vad"),
        ):
            transcriber.load_model()
        assert load.call_args.args == ("nemo-parakeet-tdt-0.6b-v2",)
        assert load.call_args.kwargs["quantization"] == quantization
        assert ("CUDAExecutionProvider" in load.call_args.kwargs["providers"]) is gpu
    transcriber.load_model.cache_clear()


def test_saved_transcripts_are_reused_only_while_current(audio):
    chunks = [{"path": str(audio), "offset": 0.0}]
    fresh = [{"start": 0.0, "end": 1.0, "text": "new"}]
    old = audio.with_name("chunk.wav.en.json")
    old.write_text(json.dumps([{"start": 0, "end": 1, "text": "from Whisper"}]))
    with patch("core.transcriber.transcribe_chunk", return_value=fresh) as transcribe:
        assert transcribe_all(chunks) == fresh
        assert transcribe_all(chunks) == fresh
        assert transcribe.call_count == 1
        later = os.path.getmtime(audio) + 60
        os.utime(audio, (later, later))
        transcribe_all(chunks)
        assert transcribe.call_count == 2
