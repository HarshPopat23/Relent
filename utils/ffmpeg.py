"""Find FFmpeg once and run it with readable errors."""

import os
import subprocess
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
