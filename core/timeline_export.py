"""Hand an edit over to Premiere Pro, DaVinci Resolve or a caption file."""

import re
from fractions import Fraction
from pathlib import Path, PureWindowsPath
from urllib.parse import quote
from xml.etree import ElementTree as ET

from core.timeline import output_captions, total_frames


def file_url(path: str) -> str:
    """The form Premiere itself writes: file://localhost/D%3a/folder/name.mp4"""
    if re.match(r"^[A-Za-z]:[\\/]", path):
        drive, rest = path[0], PureWindowsPath(path).as_posix()[2:]
        return f"file://localhost/{drive}%3a{quote(rest)}"
    return "file://localhost" + quote(Path(path).as_posix())


def _add(parent: ET.Element, tag: str, text=None, **attributes) -> ET.Element:
    element = ET.SubElement(parent, tag, attributes)
    if text is not None:
        element.text = str(text)
    return element


def _rate(parent: ET.Element, rate: Fraction) -> None:
    element = _add(parent, "rate")
    _add(element, "timebase", round(rate))
    _add(element, "ntsc", "TRUE" if rate.denominator != 1 else "FALSE")


def _size(parent: ET.Element, media: dict, rate: Fraction | None = None) -> None:
    details = _add(parent, "samplecharacteristics")
    if rate:
        _rate(details, rate)
    _add(details, "width", media["width"])
    _add(details, "height", media["height"])


def to_xml(name: str, timeline: dict, media: dict) -> bytes:
    """FCP7 XML. media: path, width, height, channels (0 when there is no sound)."""
    rate, length = Fraction(timeline["rate"]), total_frames(timeline)
    root = ET.Element("xmeml", version="4")
    sequence = _add(root, "sequence", id="sequence-1")
    _add(sequence, "name", name)
    _add(sequence, "duration", length)
    _rate(sequence, rate)
    timecode = _add(sequence, "timecode")
    _rate(timecode, rate)
    _add(timecode, "string", "00:00:00:00")
    _add(timecode, "frame", 0)
    _add(timecode, "displayformat", "NDF")
    tracks = _add(sequence, "media")
    video = _add(tracks, "video")
    _size(_add(video, "format"), media, rate)
    video_track = _add(video, "track")
    channels = min(2, media["channels"])
    audio = _add(tracks, "audio") if channels else None
    audio_tracks = [_add(audio, "track") for _ in range(channels)]

    file_name = PureWindowsPath(media["path"]).name
    position = 0
    for number, clip in enumerate(timeline["clips"], start=1):
        frames = clip["out"] - clip["in"]
        for lane, track in enumerate([video_track, *audio_tracks]):
            item = _add(track, "clipitem", id=f"clip-{number}-{lane}")
            _add(item, "name", file_name)
            _add(item, "enabled", "TRUE")
            _add(item, "duration", timeline["length"])
            _rate(item, rate)
            _add(item, "start", position)
            _add(item, "end", position + frames)
            _add(item, "in", clip["in"])
            _add(item, "out", clip["out"])
            file = _add(item, "file", id="file-1")
            if number == 1 and lane == 0:
                # Described once. Later clips point to it by id.
                _add(file, "name", file_name)
                _add(file, "pathurl", file_url(media["path"]))
                _rate(file, rate)
                _add(file, "duration", timeline["length"])
                contents = _add(file, "media")
                _size(_add(contents, "video"), media, rate)
                if channels:
                    _add(_add(contents, "audio"), "channelcount", channels)
            if lane:
                source = _add(item, "sourcetrack")
                _add(source, "mediatype", "audio")
                _add(source, "trackindex", lane)
            for other in range(channels + 1):
                link = _add(item, "link")
                _add(link, "linkclipref", f"clip-{number}-{other}")
                _add(link, "mediatype", "audio" if other else "video")
                _add(link, "trackindex", max(1, other))
                _add(link, "clipindex", number)
        position += frames
    ET.indent(root)
    body = ET.tostring(root, encoding="unicode")
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n{body}\n'.encode()


def _srt_time(value: float) -> str:
    thousandths = round(value * 1000)
    hours, rest = divmod(thousandths, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    whole, rest = divmod(rest, 1000)
    return f"{hours:02}:{minutes:02}:{whole:02},{rest:03}"


def to_srt(timeline: dict, lines: list[dict]) -> str:
    return "\n".join(
        f"{number}\n{_srt_time(cue['start'])} --> {_srt_time(cue['end'])}\n{cue['text']}\n"
        for number, cue in enumerate(output_captions(timeline, lines), start=1)
    )
