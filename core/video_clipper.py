import os
import uuid
from functools import lru_cache

from utils.ffmpeg import MediaError, run_ffmpeg

CLIP_DIR = "clips"
REEL_DIR = "reels"
os.makedirs(CLIP_DIR, exist_ok=True)
os.makedirs(REEL_DIR, exist_ok=True)

# Small padding so clips don't feel abruptly cut off mid-word.
PAD_SECONDS = 0.15
# A very short fade at each cut stops clicks without being heard as a fade.
FADE_SECONDS = 0.015
# Usual loudness for online video, with room below 0 dB so the sound cannot distort.
LOUDNESS = "loudnorm=I=-14:TP=-1.5:LRA=11"

CPU_ENCODER = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]
NVENC_ENCODER = ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "21", "-b:v", "0"]


@lru_cache(maxsize=1)
def _nvenc_works() -> bool:
    """Encode a tiny test clip. FFmpeg can list NVENC even without a usable NVIDIA GPU."""
    test_clip = ["-f", "lavfi", "-i", "color=s=256x256:r=30:d=0.2"]
    try:
        run_ffmpeg([*test_clip, *NVENC_ENCODER, "-f", "null", "-"], "NVENC is unavailable.")
    except MediaError:
        return False
    return True


def _encoder() -> list[str]:
    """Choose the encoder from VIDEO_ENCODER: auto (default), cpu or nvenc."""
    choice = os.getenv("VIDEO_ENCODER", "auto").strip().lower() or "auto"
    if choice not in {"auto", "cpu", "nvenc"}:
        raise MediaError("VIDEO_ENCODER must be auto, cpu or nvenc.")
    if choice == "cpu":
        return CPU_ENCODER
    if _nvenc_works():
        return NVENC_ENCODER
    if choice == "nvenc":
        raise MediaError(
            "NVENC is not available. Set VIDEO_ENCODER=auto or update your GPU driver."
        )
    return CPU_ENCODER


def _merge_padded_ranges(segments: list[dict]) -> list[tuple[float, float]]:
    """Pad each segment, then join ranges that touch so no source time is used twice."""
    ranges: list[tuple[float, float]] = []
    for segment in sorted(segments, key=lambda item: item["start"]):
        start = max(0.0, segment["start"] - PAD_SECONDS)
        end = segment["end"] + PAD_SECONDS
        if ranges and start <= ranges[-1][1]:
            ranges[-1] = (ranges[-1][0], max(ranges[-1][1], end))
        else:
            ranges.append((start, end))
    return ranges


def _cut_clip(video_path: str, start: float, end: float, out_path: str, encoder: list[str]) -> None:
    """Cut exactly [start, end] out of the source video. Padding is applied by the caller."""
    duration = max(0.4, end - start)
    fade_out = duration - FADE_SECONDS
    # The picture must never end before the sound: a missing frame shows as a freeze at the join.
    # Sound stays uncompressed here because AAC adds a little silence to every clip.
    run_ffmpeg(
        ["-ss", f"{start:.3f}", "-i", video_path, "-map", "0:v:0", "-map", "0:a:0?"]
        + ["-vf", "fps=source_fps,tpad=stop_mode=clone:stop_duration=1"]
        + [
            "-af",
            f"afade=t=in:d={FADE_SECONDS},afade=t=out:st={fade_out:.3f}:d={FADE_SECONDS},apad",
        ]
        + ["-t", f"{duration:.3f}", *encoder, "-pix_fmt", "yuv420p"]
        + ["-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2"]
        + ["-avoid_negative_ts", "make_zero", out_path],
        "Could not cut this clip.",
    )


def _concat_clips(clip_paths: list[str], out_path: str) -> None:
    """Join clips. The picture is copied because every clip has the same settings.
    The sound is encoded once, as one track, at a normal loudness."""
    list_file = os.path.join(CLIP_DIR, f"concat_{uuid.uuid4().hex}.txt")

    with open(list_file, "w", encoding="utf-8") as f:
        for path in clip_paths:
            normalized_path = os.path.abspath(path).replace("\\", "/")
            f.write(f"file '{normalized_path}'\n")

    arguments = [
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        list_file,
        "-c:v",
        "copy",
        "-af",
        f"aresample=async=1:first_pts=0,{LOUDNESS}",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "48000",
        "-movflags",
        "+faststart",
        out_path,
    ]

    try:
        run_ffmpeg(arguments, "Could not join the clips.")
    finally:
        if os.path.exists(list_file):
            os.remove(list_file)


def _render(
    video_path: str, ranges: list[tuple[float, float]], output_path: str, encoder: list[str]
) -> None:
    clip_paths = []
    try:
        for start, end in ranges:
            clip_path = os.path.join(CLIP_DIR, f"clip_{uuid.uuid4().hex}.mov")
            clip_paths.append(clip_path)
            _cut_clip(video_path, start, end, clip_path, encoder)
        _concat_clips(clip_paths, output_path)
    finally:
        for path in clip_paths:
            if os.path.exists(path):
                os.remove(path)


def build_reel(
    video_path: str, selected_segments: list[dict], output_name: str | None = None
) -> str:
    """
    Cut `video_path` at each selected segment's [start, end] and merge the
    pieces, in order, into one output video.

    selected_segments: the list returned by
    script_generator.select_segments_for_request() — each item must have
    "start" and "end" (seconds, relative to the full source video).

    Returns the path to the final reel video (.mp4).
    """
    if not video_path or not os.path.exists(video_path):
        raise FileNotFoundError(
            "No source video available to clip (the source may have been audio-only)."
        )

    if not selected_segments:
        raise ValueError("No segments were selected — nothing to clip.")

    ranges = _merge_padded_ranges(selected_segments)
    output_path = os.path.join(REEL_DIR, output_name or f"reel_{uuid.uuid4().hex}.mp4")
    encoder = _encoder()
    try:
        _render(video_path, ranges, output_path, encoder)
    except MediaError:
        if encoder == CPU_ENCODER or os.getenv("VIDEO_ENCODER", "").strip().lower() == "nvenc":
            raise
        # The GPU can be busy or out of memory. Clips must share one encoder, so start again.
        _render(video_path, ranges, output_path, CPU_ENCODER)
    return output_path
