import os
import uuid
from contextlib import contextmanager
from fractions import Fraction
from functools import lru_cache, partial

from core import captions as big_small
from core import color, poster, spotlight, vision, zoom
from core.timeline import CAPTION_COLORS, output_captions, output_words, split_caption
from utils.ffmpeg import (
    MediaError,
    ffmpeg_version,
    frame_rate,
    media_info,
    run_ffmpeg,
    run_ffmpeg_on_video,
)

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

# Windows takes commands of up to 32,767 letters.
LONGEST_FILTER = 20000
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


def _merge_padded_ranges(
    segments: list[dict], lines: list[dict] | None = None
) -> list[tuple[float, float]]:
    """Pad each segment, then join ranges that touch or continue the same speech."""
    ranges: list[tuple[float, float]] = []
    previous = None
    for segment in sorted(segments, key=lambda item: item["start"]):
        start = max(0.0, segment["start"] - PAD_SECONDS)
        end = segment["end"] + PAD_SECONDS
        number = segment.get("line")
        if lines and number is not None:
            if number:
                start = max(start, min(segment["start"], lines[number - 1]["end"]))
            if number + 1 < len(lines):
                end = min(end, max(segment["end"], lines[number + 1]["start"]))
        if ranges and (start <= ranges[-1][1] or _continues(previous, segment)):
            ranges[-1] = (ranges[-1][0], max(ranges[-1][1], end))
        else:
            ranges.append((start, end))
        previous = segment
    return ranges


def kept_ranges(segments: list[dict], lines: list[dict] | None = None) -> list[tuple[float, float]]:
    """The parts of the source, in seconds, that a selection of lines keeps.

    With all lines of the video, the padding stops where a line begins that is left out. Else the
    first word of that line, for example of an advert, can still be heard.
    """
    return _merge_padded_ranges(segments, lines)


def reel_seconds(segments: list[dict]) -> float:
    """Length of the finished reel, including the padding and pauses that are kept."""
    return sum(end - start for start, end in _merge_padded_ranges(segments))


def _cut_clip(
    video_path: str,
    start: float,
    end: float,
    out_path: str,
    encoder: list[str],
    rate: Fraction,
    look: str = "",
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
    picture = f"fps={rate}:start_time=0,tpad=stop_mode=clone:stop=-1,trim=end_frame={frames}{look}"
    with _filter_option(picture) as filters:
        _run_cut(video_path, start, filters, fades, samples, encoder, out_path)


@contextmanager
def _filter_option(picture: str):
    """The option for FFmpeg. Windows does not take very long commands, so many zooms go in a file."""
    if len(picture) < LONGEST_FILTER:
        yield ["-vf", picture]
        return
    path = os.path.join(CLIP_DIR, f"filter_{uuid.uuid4().hex}.txt")
    with open(path, "w", encoding="utf-8") as file:
        file.write(picture)
    try:
        # The name of the option changed in FFmpeg 7.
        yield [f"-{'/filter' if ffmpeg_version() >= 7 else 'filter_script'}:v", path]
    finally:
        os.remove(path)


def _run_cut(video_path, start, filters, fades, samples, encoder, out_path) -> None:
    run_ffmpeg_on_video(
        ["-ss", f"{start:.6f}", "-i", video_path, "-map", "0:v:0", "-map", "0:a:0?"]
        + filters
        + [
            "-af",
            f"aresample={AUDIO_RATE}:async=1:first_pts=0,{fades},apad,atrim=end_sample={samples}",
        ]
        + [*encoder, "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", "-ac", "2"]
        + ["-avoid_negative_ts", "make_zero", out_path],
        video_path,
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
    video_path: str,
    ranges: list[tuple[float, float]],
    output_path: str,
    encoder: list[str],
    looks: list[str] | None = None,
) -> None:
    clip_paths = []
    rate = frame_rate(video_path)
    try:
        for (start, end), look in zip(ranges, looks or [""] * len(ranges), strict=True):
            clip_path = os.path.join(CLIP_DIR, f"clip_{uuid.uuid4().hex}.mov")
            clip_paths.append(clip_path)
            _cut_clip(video_path, start, end, clip_path, encoder, rate, look)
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


SHAPES = {"vertical": (1080, 1920), "square": (1080, 1080)}
CAPTION_CHARACTERS = {"source": 42, "square": 30, "vertical": 24}


def _crop(shape: str, steps: list[tuple], zooms: str = "", big: bool = False) -> str:
    """steps: (first frame, crop center) for each camera shot of this piece, in order. A third value
    is the number of frames in which the crop slides there.

    zooms: the filters of the zooms in this piece. big: the crop has more pixels than the finished
    video. Then the zoom comes before the picture gets smaller, so nothing of them is lost.
    """
    if shape not in SHAPES:
        return zooms
    width, height = SHAPES[shape]
    center = ""
    for number, (first, value, *slow) in reversed(list(enumerate(steps))):
        here = f"{value:.4f}"
        if number and slow:
            before = steps[number - 1][1]
            way = f"min(1,(n-{first}+1)/{slow[0]})"
            here = f"({before:.4f}+{value - before:.4f}*(0.5-0.5*cos(PI*{way})))"
        center = f"if(lt(n,{steps[number + 1][0]}),{here},{center})" if center else here
    size = f",scale={width}:{height},setsar=1"
    return (
        f",crop=w='min(iw,ih*{width}/{height})':h='min(ih,iw*{height}/{width})'"
        f":x='max(0,min(iw-ow,iw*{center}-ow/2))':y='(ih-oh)/2'"
    ) + (zooms + size if big else size + zooms)


def _short_captions(cues: list[dict], shape: str) -> list[dict]:
    """Split lines into short captions. Times inside a line are estimated from its length."""
    found = []
    for cue in cues:
        parts = split_caption(cue["text"], CAPTION_CHARACTERS[shape])
        letters, start = sum(map(len, parts)) or 1, cue["start"]
        for part in parts:
            end = start + (cue["end"] - cue["start"]) * len(part) / letters
            found.append({"start": start, "end": end, "text": part})
            start = end
    return found


def _caption_file(cues: list[dict], shape: str) -> str:
    """Write short captions as an ASS file."""
    width, height = SHAPES.get(shape, (1920, 1080))
    size, margin = (72, 420) if shape == "vertical" else (58, 90)

    def stamp(value: float) -> str:
        hundredths = max(0, round(value * 100))
        return (
            f"{hundredths // 360000}:{hundredths // 6000 % 60:02}:"
            f"{hundredths // 100 % 60:02}.{hundredths % 100:02}"
        )

    events = []
    for cue in cues:
        # Braces and backslashes are commands in an ASS file.
        text = cue["text"].replace("\\", "/").replace("{", "(").replace("}", ")")
        events.append(f"Dialogue: 0,{stamp(cue['start'])},{stamp(cue['end'])},Main,,0,0,0,,{text}")
    path = os.path.join(CLIP_DIR, f"captions_{uuid.uuid4().hex}.ass")
    with open(path, "w", encoding="utf-8") as file:
        file.write(
            f"[Script Info]\nScriptType: v4.00+\nPlayResX: {width}\nPlayResY: {height}\n"
            "WrapStyle: 2\nScaledBorderAndShadow: yes\n\n[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, BackColour, Bold,"
            " BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV\n"
            f"Style: Main,Arial,{size},&H00FFFFFF,&H00000000,&H64000000,-1,1,4,0,2,60,60,{margin}\n"
            "\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV,"
            " Effect, Text\n" + "\n".join(events) + "\n"
        )
    return path


def _crop_steps(timeline: dict, crops: list | None, number: int) -> list[tuple[int, float]]:
    center = timeline.get("crop_x")
    if center is not None or not crops:
        return [(0, 0.5 if center is None else center)]
    return crops[number]


def crop_box(shape: str, center: float, width: int, height: int) -> tuple:
    """Left, top, right and bottom edge (0 to 1) of the part of the picture that stays."""
    if shape not in SHAPES:
        return 0.0, 0.0, 1.0, 1.0
    ratio = SHAPES[shape][0] / SHAPES[shape][1]
    wide = min(1.0, height * ratio / width)
    high = min(1.0, width / ratio / height)
    left = min(1 - wide, max(0.0, center - wide / 2))
    return left, (1 - high) / 2, left + wide, (1 + high) / 2


class Boxes:
    """The part of the picture that is seen at a frame of a piece, without a zoom.

    jumps: frames of the source where a vertical or square video goes to another place at once.
    """

    def __init__(self, video_path: str, timeline: dict, crops: list | None):
        info, count = media_info(video_path), range(len(timeline["clips"]))
        self.size = info["width"] or 1920, info["height"] or 1080
        self.shape = timeline["shape"]
        self.steps = [_crop_steps(timeline, crops, number) for number in count]
        self.jumps = [
            clip["in"] + first
            for clip, steps in zip(timeline["clips"], self.steps, strict=True)
            for first, _, *slow in steps[1:]
            if not slow
        ]

    def __call__(self, number: int, inside: int) -> tuple:
        return crop_box(self.shape, zoom.center_at(self.steps[number], inside), *self.size)


def caption_boxes(timeline: dict, lines: list[dict], plan: dict | None) -> list[dict]:
    """Where the captions stand, as parts of the picture, with their seconds in the edit."""
    if not timeline["captions"]:
        return []
    if plan and plan["words"]:
        width, height = plan["size"]
        found = []
        for word in plan["words"]:
            top, bottom = word["y"] - 0.75 * word["size"], word["y"] + 0.2 * word["size"]
            box = (
                word["x"] / width,
                top / height,
                (word["x"] + word["width"]) / width,
                bottom / height,
            )
            entry = {"start": word["start"], "until": word["until"], "box": box}
            found.append({**entry, "dark": bool(word.get("dark"))})
        return found
    # Clean captions are one or two rows at the bottom, see _caption_file.
    box = (0.1, 0.69, 0.9, 0.79) if timeline["shape"] == "vertical" else (0.2, 0.8, 0.8, 0.92)
    return [
        {"start": cue["start"], "until": cue["end"], "box": box}
        for cue in output_captions(timeline, lines)
    ]


def find_moves(
    video_path: str,
    timeline: dict,
    crops: list | None = None,
    looks: dict | None = None,
    report=None,
    captions: list[dict] = (),
) -> list[dict]:
    """What the zooms of this edit do, see zoom.moves. New pictures are added to looks."""
    zooms = timeline.get("zooms", [])
    if not zooms:
        return []
    pieces = []
    for clip in timeline["clips"]:
        for one in zooms:
            # Also a few seconds before and after it, to know what is a title. See zoom.AROUND.
            wide = round(zoom.AROUND * Fraction(timeline["rate"]))
            start, end = max(one["in"] - wide, clip["in"]), min(one["out"] + wide, clip["out"])
            if start < end:
                pieces.append({"id": 0, "in": start, "out": end})
    if not pieces:
        return []
    looks = vision.look_at_pieces(video_path, {**timeline, "clips": pieces}, looks, report)
    return zoom.moves(timeline, looks, Boxes(video_path, timeline, crops), captions)


def _seen_boxes(timeline: dict, crops: list | None, width: int, height: int) -> list[list[tuple]]:
    """For vision.seen_in_edit: the part of the picture that is seen from each frame of each piece."""
    every = max(1, round(Fraction(timeline["rate"]) / 3))
    shape, result = timeline["shape"], []
    for number in range(len(timeline["clips"])):
        steps = _crop_steps(timeline, crops, number)
        found = [(first, crop_box(shape, center, width, height)) for first, center, *_ in steps]
        # Where the crop only slides, no caption has to look for a new place.
        slides = {
            first + part
            for first, _, *slow in steps
            if slow
            for part in range(0, slow[0] + every, every)
        }
        if slides:
            still = [
                (first, box)
                for (first, box), step in zip(found, steps, strict=True)
                if len(step) == 2
            ]
            moving = [
                (inside, crop_box(shape, zoom.center_at(steps, inside), width, height), True)
                for inside in sorted(slides)
            ]
            found = sorted([*still, *moving], key=lambda entry: entry[0])
        result.append(found)
    return result


def plan_all(
    video_path: str,
    timeline: dict,
    lines: list[dict],
    crops: list | None = None,
    looks: dict | None = None,
    report=None,
) -> dict:
    """The plan of captions and zooms: words, size and moves.

    The captions come first, and they are the same as without a zoom. The zooms respect them.
    """
    looks = {} if looks is None else looks
    styled = timeline["captions"] and timeline.get("caption_style", "clean") != "clean"
    plan = {"words": [], "size": (1920, 1080)}
    if styled:
        plan = plan_captions(video_path, timeline, lines, crops, looks, report)
    words = caption_boxes(timeline, lines, plan)
    return {**plan, "moves": find_moves(video_path, timeline, crops, looks, report, words)}


def plan_captions(
    video_path: str,
    timeline: dict,
    lines: list[dict],
    crops: list | None = None,
    looks: dict | None = None,
    report=None,
) -> dict:
    """Every word of the edit with its size, place and time, and the size of the picture.

    The finished video and the player of the app both use this plan, so they show the same.
    looks: what vision.look_at_pieces already found. New pictures are added to it.
    """
    shape, info = timeline["shape"], media_info(video_path)
    width, height = info["width"] or 1920, info["height"] or 1080
    size = SHAPES.get(shape, (width, height))
    words, style = output_words(timeline, lines), timeline.get("caption_style")
    if style == "spotlight":
        found, place = spotlight.phrases(words, big_small.kind_of(*size)), spotlight.place
    elif style in poster.LOOKS:
        found = poster.phrases(words, big_small.kind_of(*size))
        place = partial(poster.place, style=style, color=poster.color_of(timeline))
    else:
        found, place = big_small.phrases(words), big_small.place
    if not found:
        return {"words": [], "size": size}
    boxes = _seen_boxes(timeline, crops, width, height)
    looks = vision.look_at_pieces(video_path, timeline, looks, report)
    seen = vision.seen_in_edit(timeline, looks, boxes)
    return {"words": place(found, seen, *size), "size": size}


def render_timeline(
    video_path: str,
    timeline: dict,
    lines: list[dict] | None = None,
    crops: list[list[tuple]] | None = None,
    output_name: str | None = None,
    report=None,
    plan: dict | None = None,
    colors: list[dict] | None = None,
) -> str:
    """Render an edit exactly as it is: no padding, no merging, in the order it has.

    lines: the transcript, needed for captions. crops: for each piece, the result of vision.follow_faces.
    plan: words, size and moves, when they are known already, see core/caption_plan.py.
    colors: the same for the colors, see color.plan.
    """
    if not video_path or not os.path.exists(video_path):
        raise FileNotFoundError("The source video of this project is missing.")
    rate = Fraction(timeline["rate"])
    if colors is None and color.used(timeline):
        looks = vision.look_at_pieces(video_path, timeline, {}, report)
        colors = color.plan(timeline, color.study(timeline, looks))
    info = media_info(video_path) if colors else {}
    if info.get("hdr"):
        raise MediaError(color.NO_HDR)
    ranges, looks, files = [], [], []
    # Captions of the whole edit, because one line can go through several pieces.
    styled = timeline["captions"] and timeline.get("caption_style", "clean") != "clean"
    plain = timeline["captions"] and not styled
    captions = output_captions(timeline, lines or []) if plain else []
    captions, position = _short_captions(captions, timeline["shape"]), 0.0
    words, size, moves = [], (0, 0), []
    if styled or timeline.get("zooms"):
        plan = plan or plan_all(video_path, timeline, lines or [], crops, report=report)
        moves = plan.get("moves", [])
    if styled:
        words, size = plan["words"], plan["size"]
    if report and (styled or moves):
        report("Rendering video", 0.4)
    # Zoom first, before a vertical or square picture gets its final size. From a big video nothing is
    # lost then, and from a small one it is more than two times faster and looks the same.
    big = bool(moves)

    def color_file(number: int) -> str:
        if number not in tables:
            tables[number] = f"{CLIP_DIR}/color_{uuid.uuid4().hex}.cube"
            files.append(tables[number])
            color.write_cube(color.table(colors[number]), tables[number])
        return tables[number]

    tables: dict[int, str] = {}
    try:
        for number, clip in enumerate(timeline["clips"]):
            # Start a quarter of a frame early, so rounding can never skip the first frame.
            start = max(0.0, float((clip["in"] - Fraction(1, 4)) / rate))
            ranges.append((start, start + float((clip["out"] - clip["in"]) / rate)))
            zooms = zoom.filters(moves, clip["in"], clip["out"])
            look = _crop(timeline["shape"], _crop_steps(timeline, crops, number), zooms, big)
            if colors:
                # Before the captions, so that those keep their own colors.
                look += color.filters(colors, clip["in"], clip["out"], color_file, info)
            length = float((clip["out"] - clip["in"]) / rate)
            cues = [
                {
                    "start": max(0.0, cue["start"] - position),
                    "end": min(length, cue["end"] - position),
                    "text": cue["text"],
                }
                for cue in captions
                if min(position + length, cue["end"]) - max(position, cue["start"]) > 0.01
            ]
            if words:
                path = os.path.join(CLIP_DIR, f"captions_{uuid.uuid4().hex}.ass")
                here = words, position, position + length, *size, path
                if timeline["caption_style"] == "spotlight":
                    chosen = timeline.get("caption_color") or CAPTION_COLORS[0]
                    written = spotlight.write(*here, chosen)
                elif timeline["caption_style"] in poster.LOOKS:
                    written = poster.write(*here)
                else:
                    written = big_small.write(*here)
                if written:
                    files.append(path)
                    fonts = big_small.font_folder(CLIP_DIR)
                    look += f",ass=filename={CLIP_DIR}/{os.path.basename(path)}:fontsdir={fonts}"
            position += length
            if cues:
                files.append(_caption_file(cues, timeline["shape"]))
                # A relative path with forward slashes needs no escaping, also on Windows.
                look += f",ass=filename={CLIP_DIR}/{os.path.basename(files[-1])}"
            looks.append(look)
        output_path = os.path.join(REEL_DIR, output_name or f"reel_{uuid.uuid4().hex}.mp4")
        encoder = _encoder()
        try:
            _render(video_path, ranges, output_path, encoder, looks)
        except MediaError:
            if encoder == CPU_ENCODER or os.getenv("VIDEO_ENCODER", "").strip().lower() == "nvenc":
                raise
            _render(video_path, ranges, output_path, CPU_ENCODER, looks)
        return output_path
    finally:
        for path in files:
            os.remove(path)
