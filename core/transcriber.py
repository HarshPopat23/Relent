"""Relent AI - English speech-to-text with Parakeet.

Silero VAD finds the speech, Parakeet transcribes it, and token times become
sentence-sized segments that the reel builder can cut.
"""

import gc
import json
import os
import re
import sys
import wave
from functools import lru_cache

# Ensure UTF-8 output
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def safe_print(text: str = "") -> None:
    try:
        print(text)
    except Exception:
        try:
            encoding = sys.stdout.encoding or "utf-8"
            print(str(text).encode(encoding, errors="replace").decode(encoding, errors="replace"))
        except Exception:
            pass


# English-only Parakeet. Runs through ONNX Runtime, so PyTorch is not needed.
SPEECH_MODEL = "nemo-parakeet-tdt-0.6b-v2"
# Change this name when the way lines are built changes, so old saved transcripts are not reused.
CACHE_SUFFIX = "parakeet-v2-lines4.json"

# Reels are cut at segment edges, so segments must be sentence-sized.
MAX_SEGMENT_SECONDS = 12.0
MAX_PAUSE_SECONDS = 0.8
# Used only when the model gives no end time for a token.
LAST_TOKEN_SECONDS = 0.3
_SENTENCE_END = re.compile(r"[.?!][\"')\]]*$")


@lru_cache(maxsize=1)
def load_model():
    """Load Parakeet with Silero VAD. The first run downloads both models."""
    import onnx_asr
    import onnxruntime

    use_gpu = "CUDAExecutionProvider" in onnxruntime.get_available_providers()
    providers = ["CPUExecutionProvider"]
    if use_gpu:
        providers.insert(0, "CUDAExecutionProvider")
    safe_print(f"Loading {SPEECH_MODEL} on {'GPU' if use_gpu else 'CPU'}...")

    # int8 is the smaller, faster export for CPUs. GPUs run the full-precision model.
    model = onnx_asr.load_model(
        SPEECH_MODEL, quantization=None if use_gpu else "int8", providers=providers
    )
    vad = onnx_asr.load_vad("silero", providers=["CPUExecutionProvider"])
    return model.with_timestamps().with_vad(
        # Long pieces give the model context. With short ones it ends a sentence at every pause.
        vad,
        max_speech_duration_s=30,
        min_silence_duration_ms=1000,
        speech_pad_ms=100,
    )


def _words(result) -> list[dict]:
    """Join tokens into words with times measured from the start of the audio file."""
    tokens = result.tokens or []
    starts = result.timestamps or []
    ends = result.end_timestamps or [None] * len(tokens)
    words = []
    new_word = True
    for token, start, end in zip(tokens, starts, ends, strict=True):
        # The model can send a space as its own token, for example " " then "ed" for "education".
        if not token.strip(" \u2581"):
            new_word = True
            continue
        begin = result.start + start
        finish = result.start + (start + LAST_TOKEN_SECONDS if end is None else end)
        finish = min(max(finish, begin), max(result.end, begin))
        if words and not new_word and not token.startswith((" ", "\u2581")):
            words[-1]["text"] += token
            words[-1]["end"] = finish
        else:
            words.append({"start": begin, "end": finish, "text": token.lstrip(" \u2581")})
        new_word = False
    return words


def _sentences(words: list[dict]) -> list[list[dict]]:
    """Split at sentence ends, long pauses, or the length limit."""
    groups = []
    for word in words:
        current = groups[-1] if groups else None
        if (
            current is None
            or _SENTENCE_END.search(current[-1]["text"])
            or word["start"] - current[-1]["end"] > MAX_PAUSE_SECONDS
            or word["end"] - current[0]["start"] > MAX_SEGMENT_SECONDS
        ):
            groups.append([word])
        else:
            current.append(word)
    return groups


def transcribe_chunk(chunk_path: str, chunk_offset: float) -> list[dict]:
    """Transcribe one 16 kHz mono WAV file into sentence-sized segments."""
    with wave.open(chunk_path, "rb") as audio:
        if audio.getnframes() == 0:
            return []

    # The speech detector stops at every short pause, often in the middle of a sentence.
    # Join all its words first, so only sentence ends and long pauses start a new line.
    words = [word for result in load_model().recognize(chunk_path) for word in _words(result)]
    return [
        {
            "start": round(chunk_offset + sentence[0]["start"], 2),
            "end": round(chunk_offset + sentence[-1]["end"], 2),
            "text": " ".join(word["text"] for word in sentence),
            # Needed to cut single words, such as "um".
            "words": [
                [
                    round(chunk_offset + word["start"], 2),
                    round(chunk_offset + word["end"], 2),
                    word["text"],
                ]
                for word in sentence
            ],
        }
        for sentence in _sentences(words)
    ]


def unload_transcribers() -> None:
    """Free the speech model's memory."""
    load_model.cache_clear()
    gc.collect()


def _read_cache(cache_file: str, chunk_path: str) -> list[dict] | None:
    """Return a saved transcript only when it is newer than its audio."""
    try:
        if os.path.getmtime(cache_file) < os.path.getmtime(chunk_path):
            return None
        with open(cache_file, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def transcribe_all(wav_chunks: list[dict]) -> list[dict]:
    """Transcribe all audio chunks and return one flat, time-ordered list of segments."""
    all_segments = []
    total_chunks = len(wav_chunks)

    for i, chunk in enumerate(wav_chunks, start=1):
        cache_file = f"{chunk['path']}.{CACHE_SUFFIX}"
        segments = _read_cache(cache_file, chunk["path"])
        if segments is None:
            safe_print(f"Transcribing part {i}/{total_chunks}...")
            segments = transcribe_chunk(chunk["path"], chunk["offset"])
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(segments, f, ensure_ascii=False)
        else:
            safe_print(f"Loaded saved transcript for part {i}/{total_chunks}.")
        all_segments.extend(segments)

    # The line number tells the reel builder which lines follow each other.
    for number, segment in enumerate(all_segments):
        segment["line"] = number

    unload_transcribers()
    safe_print("Transcription completed.")
    return all_segments


def segments_to_text(segments: list[dict]) -> str:
    """Join segment texts into one plain transcript string."""
    return " ".join(s["text"] for s in segments).strip()
