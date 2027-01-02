"""Find FFmpeg once and run it with readable errors."""

import os
import re
import subprocess
from fractions import Fraction
from functools import lru_cache


class MediaError(Exception):
    """A media failure with a message that is safe to show the user."""


@lru_cache(maxsize=1)
def ffmpeg_path() -> str:
    """Use FFMPEG_PATH when set, then the bundled static build, then the system FFmpeg."""
    configured = os.getenv("FFMPEG_PATH", "").strip()
    if configured:
        return configured
    try:
        import static_ffmpeg

        return static_ffmpeg.run.get_or_fetch_platform_executables_else_raise()[0]
    except Exception:
        return "ffmpeg"


@lru_cache(maxsize=1)
def ffmpeg_version() -> int:
    """The first number of the version. A build without a number is a new one."""
    run = subprocess.run([ffmpeg_path(), "-version"], capture_output=True)
    found = re.match(r"ffmpeg version n?(\d+)\.", run.stdout.decode("utf-8", "replace"))
    return int(found[1]) if found else 99


def run_ffmpeg(arguments: list[str], failure: str) -> None:
    """Run FFmpeg and raise MediaError with the last useful line when it fails."""
    command = [ffmpeg_path(), "-hide_banner", "-nostdin", "-loglevel", "error", "-y", *arguments]
    try:
        subprocess.run(command, check=True, capture_output=True)
    except FileNotFoundError as exc:
        raise MediaError("FFmpeg was not found. Install it or set FFMPEG_PATH in .env.") from exc
    except subprocess.CalledProcessError as exc:
        lines = exc.stderr.decode("utf-8", "replace").strip().splitlines()
        raise MediaError(f"{failure} FFmpeg said: {lines[-1] if lines else 'no details'}") from exc


# A big AV1 video needs a lot of memory to read. When it does not fit, FFmpeg does not say so. It
# reports broken data. The NVIDIA GPU, or one thread instead of many, needs much less memory.
READ_WAYS: list[list[str]] = [[], ["-c:v", "av1_cuvid"], ["-threads", "1"]]
_CANNOT_READ = re.compile(
    r"submitting packet to decoder|Decoding error|Memory allocation error|Cannot allocate memory|"
    r"received no packets|Failed to decode frame|Decode error rate"
)
_way_that_works: dict[tuple[str, float], int] = {}


def _ways(video_path: str) -> list[int]:
    """Numbers of the ways to try, the one that worked for this file first."""
    known = _way_that_works.get(_file_key(video_path), 0)
    return [known, *(way for way in range(len(READ_WAYS)) if way != known)]


def cannot_read(log: str) -> bool:
    """True when FFmpeg could not read all pictures of a video."""
    return bool(_CANNOT_READ.search(log))


def _file_key(path: str) -> tuple[str, float]:
    try:
        return path, os.path.getmtime(path)
    except OSError:
        return path, 0.0


def read_ways(video_path: str):
    """Input options to try one after the other. Send True when a way read the video."""
    for way in _ways(video_path):
        worked = yield READ_WAYS[way]
        if worked:
            _way_that_works[_file_key(video_path)] = way
            return


def run_ffmpeg_on_video(arguments: list[str], video_path: str, failure: str) -> str:
    """Run FFmpeg on the picture of a video. Tries other ways when the picture cannot be read.

    arguments must have "-i", video_path in them. Returns what FFmpeg wrote to its log.
    """
    place = next(
        i for i, word in enumerate(arguments) if word == "-i" and arguments[i + 1] == video_path
    )
    usable, last_error, unreadable = None, "", False
    for way in _ways(video_path):
        command = [ffmpeg_path(), "-hide_banner", "-nostdin", "-nostats", "-y"]
        command += [*arguments[:place], *READ_WAYS[way], *arguments[place:]]
        try:
            run = subprocess.run(command, capture_output=True)
        except FileNotFoundError as exc:
            raise MediaError(
                "FFmpeg was not found. Install it or set FFMPEG_PATH in .env."
            ) from exc
        log = run.stderr.decode("utf-8", "replace")
        broken = cannot_read(log)
        if run.returncode == 0 and not broken:
            _way_that_works[_file_key(video_path)] = way
            return log
        if run.returncode == 0 and usable is None:
            # A few broken frames. Another way may read all of them.
            usable = way
        unreadable = unreadable or broken
        if run.returncode and not last_error:
            last_error = (log.strip().splitlines() or ["no details"])[-1]
        if not unreadable:
            # Another problem, such as a full disk. Reading in another way would not help.
            break
    if usable is not None:
        command = [ffmpeg_path(), "-hide_banner", "-nostdin", "-nostats", "-y"]
        command += [*arguments[:place], *READ_WAYS[usable], *arguments[place:]]
        run = subprocess.run(command, capture_output=True)
        if run.returncode == 0:
            return run.stderr.decode("utf-8", "replace")
    if unreadable:
        raise MediaError(
            f"{failure} This computer could not read the picture of the video. Close other "
            "programs and try again, or use a 1080p MP4 with H.264."
        )
    raise MediaError(f"{failure} FFmpeg said: {last_error}")


# Usual frame rates. FFmpeg prints rounded values, such as 29.97 for 30000/1001.
FRAME_RATES = [
    Fraction(24000, 1001),
    Fraction(24),
    Fraction(25),
    Fraction(30000, 1001),
    Fraction(30),
    Fraction(50),
    Fraction(60000, 1001),
    Fraction(60),
]


def frame_rate(video_path: str) -> Fraction:
    """Return the usual frame rate closest to the video's own rate, or 30 when it is unknown."""
    command = [ffmpeg_path(), "-hide_banner", "-nostdin", "-i", video_path]
    try:
        details = subprocess.run(command, capture_output=True).stderr.decode("utf-8", "replace")
    except FileNotFoundError as exc:
        raise MediaError("FFmpeg was not found. Install it or set FFMPEG_PATH in .env.") from exc
    found = re.search(r"Video:.*?([\d.]+) fps", details)
    if not found:
        return Fraction(30)
    return min(FRAME_RATES, key=lambda rate: abs(float(rate) - float(found.group(1))))


def media_info(path: str) -> dict:
    """Length in seconds, picture size as it is shown, sound channels and rate, start timecode."""
    command = [ffmpeg_path(), "-hide_banner", "-nostdin", "-i", path]
    try:
        details = subprocess.run(command, capture_output=True).stderr.decode("utf-8", "replace")
    except FileNotFoundError as exc:
        raise MediaError("FFmpeg was not found. Install it or set FFMPEG_PATH in .env.") from exc
    length = re.search(r"Duration: (\d+):(\d+):([\d.]+)", details)
    if not length:
        raise MediaError("Relent could not read this file.")
    hours, minutes, rest = length.groups()
    size = re.search(r"Video:.*?\b(\d{2,5})x(\d{2,5})\b", details)
    width, height = (int(size[1]), int(size[2])) if size else (0, 0)
    turned = re.search(r"rotation of (-?[\d.]+) degrees", details)
    if turned and round(abs(float(turned[1]))) % 180 == 90:
        # Phones store upright video on its side. FFmpeg turns it while reading.
        width, height = height, width
    sound = re.search(r"Audio:[^\n]*?(\d+) Hz, ([^,\n]+)", details)
    channels = 0 if not sound else 1 if sound[2].strip() == "mono" else 2
    # Cameras write the time of day here. Editors use it to find the right frame.
    clock = re.search(r"timecode\s*:\s*(\d\d:\d\d:\d\d[:;.]\d\d)", details)
    return {
        "seconds": int(hours) * 3600 + int(minutes) * 60 + float(rest),
        "width": width,
        "height": height,
        "channels": channels,
        "audio_rate": int(sound[1]) if sound else 0,
        "timecode": clock[1] if clock else "",
        **_color_facts(details, width, height),
    }


def _color_facts(details: str, width: int, height: int) -> dict:
    """How this video writes its colors: "matrix" for the numbers, "told" when the file says so.

    Many downloads do not say it. Then players use bt709 for HD and bt601 for smaller pictures. FFmpeg
    does not, so it must be told.
    """
    found = re.search(r"Video:[^\n]*?\b(?:yuv|gray|nv|p0|gbr|rgb|bgr)\w*\(([^)]*)\)", details)
    facts = found[1] if found else ""
    known = re.search(r"\b(bt709|smpte170m|bt470bg|bt2020n?c?)\b", facts)
    name = known[1] if known else "bt709" if min(width, height) >= 720 else "smpte170m"
    return {
        "matrix": "bt2020" if "2020" in name else "bt709" if name == "bt709" else "smpte170m",
        "told": bool(known),
        "full": bool(re.search(r"\bpc\b", facts)),
        "hdr": bool(re.search(r"smpte2084|arib-std-b67", facts)),
    }
