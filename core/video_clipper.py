import os
import uuid
from fractions import Fraction
from functools import lru_cache

from utils.ffmpeg import MediaError, frame_rate, run_ffmpeg

CLIP_DIR = "clips"
REEL_DIR = "reels"
os.makedirs(CLIP_DIR, exist_ok=True)
os.makedirs(REEL_DIR, exist_ok=True)

# Small padding so clips don't feel abruptly cut off mid-word.
PAD_SECONDS = 0.15
# Keep a speaker's pause between two lines that follow each other. Cutting it looks like a jump.
MAX_KEPT_PAUSE_SECONDS = 2.5
# A very short fade at each cut stops clicks without being heard as a fade.
FADE_SECONDS = 0.015
AUDIO_RATE = 48000
# Usual loudness for online video, with room below 0 dB so the sound cannot distort.
# The filter alone sometimes lets a peak through, so a limiter at -2.4 dB follows it.
LOUDNESS = (
    "loudnorm=I=-14:TP=-1.5:LRA=11,aresample=192000,"
    "alimiter=limit=0.76:level=disabled:attack=1:release=50"
)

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


def _continues(before: dict, after: dict) -> bool:
    """True when nothing was left out between two lines and the pause is a natural one."""
    if "line" not in before or after.get("line") != before["line"] + 1:
        return False
    return after["start"] - before["end"] <= MAX_KEPT_PAUSE_SECONDS


def _merge_padded_ranges(segments: list[dict]) -> list[tuple[float, float]]:
    """Pad each segment, then join ranges that touch or continue the same speech."""
    ranges: list[tuple[float, float]] = []
    previous = None
    for segment in sorted(segments, key=lambda item: item["start"]):
        start = max(0.0, segment["start"] - PAD_SECONDS)
        end = segment["end"] + PAD_SECONDS
        if ranges and (start <= ranges[-1][1] or _continues(previous, segment)):
            ranges[-1] = (ranges[-1][0], max(ranges[-1][1], end))
        else:
            ranges.append((start, end))
        previous = segment
    return ranges


def reel_seconds(segments: list[dict]) -> float:
    """Length of the finished reel, including the padding and pauses that are kept."""
    return sum(end - start for start, end in _merge_padded_ranges(segments))


def _cut_clip(
    video_path: str, start: float, end: float, out_path: str, encoder: list[str], rate: Fraction
) -> None:
    """Cut [start, end] out of the source video. Padding is applied by the caller."""
    # A whole number of frames and exactly that much sound: any difference shows as a freeze or
    # a sound that drifts at the joins. Sound stays uncompressed because AAC adds silence.
    frames = max(1, round(max(0.4, end - start) * rate))
    samples = round(frames / rate * AUDIO_RATE)
    seconds = float(frames / rate)
    fades = (
        f"afade=t=in:d={FADE_SECONDS},afade=t=out:st={seconds - FADE_SECONDS:.3f}:d={FADE_SECONDS}"
    )
    run_ffmpeg(
        ["-ss", f"{start:.3f}", "-i", video_path, "-map", "0:v:0", "-map", "0:a:0?"]
        + ["-vf", f"fps={rate}:start_time=0,tpad=stop_mode=clone:stop=-1,trim=end_frame={frames}"]
        + [
            "-af",
            f"aresample={AUDIO_RATE}:async=1:first_pts=0,{fades},apad,atrim=end_sample={samples}",
        ]
        + [*encoder, "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", "-ac", "2"]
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
        # The clips' sound is already continuous. The loudness filter can shift its last block.
        f"{LOUDNESS},aresample={AUDIO_RATE},asetpts=N/SR/TB",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        str(AUDIO_RATE),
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
    rate = frame_rate(video_path)
    try:
        for start, end in ranges:
            clip_path = os.path.join(CLIP_DIR, f"clip_{uuid.uuid4().hex}.mov")
            clip_paths.append(clip_path)
            _cut_clip(video_path, start, end, clip_path, encoder, rate)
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
