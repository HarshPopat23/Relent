"""Validate YouTube links before they reach the downloader."""

import re
from urllib.parse import parse_qs, urlsplit

VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")


def youtube_url(value: str) -> str:
    """Canonicalize one video ID before passing it to the downloader."""
    parsed = urlsplit(value.strip())
    if parsed.scheme != "https" or parsed.username or parsed.password:
        raise ValueError("Paste an HTTPS YouTube video link.")
    host = parsed.hostname
    parts = parsed.path.strip("/").split("/")
    if host == "youtu.be" and len(parts) == 1:
        video_id = parts[0]
    elif host in {"youtube.com", "www.youtube.com", "m.youtube.com"}:
        if parts == ["watch"]:
            video_id = parse_qs(parsed.query).get("v", [""])[0]
        elif len(parts) == 2 and parts[0] in {"shorts", "live", "embed"}:
            video_id = parts[1]
        else:
            video_id = ""
    else:
        video_id = ""
    if not VIDEO_ID.fullmatch(video_id):
        raise ValueError("Paste a link to one YouTube video.")
    return f"https://www.youtube.com/watch?v={video_id}"
