import os
import re
import sys
import wave

from utils.ffmpeg import ffmpeg_path, run_ffmpeg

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


DOWNLOAD_DIR = "downloads"
os.makedirs(DOWNLOAD_DIR, exist_ok=True)

# Extensions that have no video track — reels can't be cut from these.
AUDIO_ONLY_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".flac"}


# YouTube asks some connections to prove that they are not a robot. A new try does not help then.
_BLOCKED = re.compile(r"not\s+a\s+bot|HTTP\s+Error\s+429|Too\s+Many\s+Requests", re.IGNORECASE)


class VideoDownloadError(Exception):
    """A download failure with a message that is safe to show the user."""


def _is_html_response(path: str) -> bool:
    with open(path, "rb") as stream:
        header = stream.read(512).lstrip().lower()
    return header.startswith((b"<!doctype html", b"<html"))


def download_youtube_video(url: str, details: dict | None = None) -> str:
    """Download one finished YouTube video as MP4 and return its path.

    details, when given, receives the title that the video has on YouTube.
    """
    import yt_dlp

    rejected = []

    def reject_unfinished(info, *, incomplete):
        if info.get("is_live") or info.get("live_status") == "is_upcoming":
            rejected.append(info.get("id"))
            return "Live and upcoming videos are not supported."
        return None

    ydl_opts = {
        # Up to 1080p, and H.264 when there is one: every computer and every editor can read it.
        # A 4K AV1 file is slow, needs a lot of memory, and short videos are watched in 1080p.
        "format": (
            "bestvideo[height<=1080][vcodec^=avc1]+bestaudio[ext=m4a]/"
            "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/"
            "best[height<=1080][ext=mp4]/bestvideo[ext=mp4]+bestaudio[ext=m4a]/best"
        ),
        "outtmpl": os.path.join(DOWNLOAD_DIR, "%(id)s.%(ext)s"),
        "merge_output_format": "mp4",
        "quiet": True,
        "noprogress": True,
        "windowsfilenames": True,
        "noplaylist": True,
        # yt-dlp needs a JavaScript runtime to solve YouTube's download challenges.
        "js_runtimes": {"deno": {}, "node": {}},
        "match_filter": reject_unfinished,
        "socket_timeout": 20,
    }
    if os.path.dirname(ffmpeg_path()):
        ydl_opts["ffmpeg_location"] = os.path.dirname(ffmpeg_path())
    # Use the system certificates when the user configured a custom CA.
    if os.getenv("SSL_CERT_FILE") or os.getenv("SSL_CERT_DIR"):
        ydl_opts["compat_opts"] = {"no-certifi"}

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            video_path = ydl.prepare_filename(info) if info else ""
            if info and details is not None:
                details["title"] = str(info.get("title") or "").strip()
    except yt_dlp.utils.DownloadError as exc:
        if _BLOCKED.search(str(exc)):
            raise VideoDownloadError(
                "YouTube is blocking downloads from this internet connection right now. This is "
                "not a problem of your video. Use the video file instead: drop it on this page. "
                "Or try the link again in some hours."
            ) from exc
        raise VideoDownloadError(
            "YouTube download failed. Check that the video is public, then update yt-dlp."
        ) from exc

    if rejected:
        raise VideoDownloadError("Choose a finished video. Live and upcoming videos do not work.")

    # After yt-dlp merges video and audio, the extension becomes .mp4
    merged_path = os.path.splitext(video_path)[0] + ".mp4"
    if os.path.isfile(merged_path):
        video_path = merged_path
    if not os.path.isfile(video_path):
        raise VideoDownloadError("YouTube did not return a video file. Try another video.")
    if _is_html_response(video_path):
        os.remove(video_path)
        raise VideoDownloadError(
            "YouTube returned a web page instead of the video. Check your network and try again."
        )
    return video_path


def convert_to_wav(input_path: str) -> str:
    """Extract mono 16 kHz audio with FFmpeg. Reuse the result while the source is unchanged."""
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Local file not found: {input_path}")

    output_path = os.path.splitext(input_path)[0] + "_converted.wav"
    if os.path.exists(output_path) and os.path.getmtime(output_path) >= os.path.getmtime(
        input_path
    ):
        return output_path

    # Write to a temporary name, so an interrupted run never leaves a broken file behind.
    partial_path = output_path + ".partial"
    try:
        run_ffmpeg(
            ["-i", input_path, "-map", "0:a:0", "-ac", "1", "-ar", "16000"]
            + ["-c:a", "pcm_s16le", "-f", "wav", partial_path],
            "Could not read audio from this file. Check that it has a sound track.",
        )
        os.replace(partial_path, output_path)
    finally:
        if os.path.exists(partial_path):
            os.remove(partial_path)
    return output_path


def chunk_audio_with_offsets(wav_path: str, chunk_minutes: int = 10) -> list[dict]:
    """Split a WAV file at exact sample positions.

    Each offset converts a time inside a chunk back to a time in the full video.
    """
    chunks = []
    with wave.open(wav_path, "rb") as source:
        rate = source.getframerate()
        frames_per_chunk = chunk_minutes * 60 * rate
        for index, start in enumerate(range(0, source.getnframes(), frames_per_chunk)):
            chunk_path = f"{wav_path}_chunk_{index}.wav"
            source.setpos(start)
            frames = source.readframes(frames_per_chunk)
            is_current = os.path.exists(chunk_path) and os.path.getmtime(
                chunk_path
            ) >= os.path.getmtime(wav_path)
            if not is_current:
                with wave.open(chunk_path, "wb") as chunk:
                    chunk.setparams(source.getparams())
                    chunk.writeframes(frames)
            chunks.append({"path": chunk_path, "offset": start / rate})
    return chunks


def process_input(source: str) -> dict:
    """Accept a YouTube URL, local audio path, or local video path.

    Returns:
        {
            "video_path": str | None,   # None when the source has no video track
            "wav_chunks": [{"path": str, "offset": float}, ...],
        }

    BREAKING CHANGE from the old version: this used to return `list[str]` (just
    chunk paths). It now returns a dict, because reel-building needs both the
    original video file and each chunk's time offset. main.py has been updated
    to match.
    """
    source = source.strip()
    video_path = None
    details: dict = {}

    if source.startswith("http://") or source.startswith("https://"):
        safe_print("Detected YouTube URL. Downloading video...")
        video_path = download_youtube_video(source, details)
        wav_path = convert_to_wav(video_path)
    else:
        ext = os.path.splitext(source)[1].lower()
        if ext in AUDIO_ONLY_EXTS:
            safe_print("Detected local audio-only file. No video track available for reels.")
            wav_path = convert_to_wav(source)
        else:
            safe_print("Detected local video file. Converting audio for transcription...")
            video_path = source
            wav_path = convert_to_wav(source)

    safe_print("Chunking audio...")
    wav_chunks = chunk_audio_with_offsets(wav_path)
    safe_print(f"Audio ready - {len(wav_chunks)} chunk(s) created.")

    return {"video_path": video_path, "wav_chunks": wav_chunks, "title": details.get("title", "")}
