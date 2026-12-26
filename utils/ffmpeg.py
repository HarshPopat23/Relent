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
    }
