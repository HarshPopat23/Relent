"""Hand an edit over to Premiere Pro, DaVinci Resolve or a caption file."""

import re
from fractions import Fraction
from pathlib import Path, PureWindowsPath
from urllib.parse import quote
from xml.etree import ElementTree as ET

from core.timeline import output_captions, split_caption, total_frames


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


def timecode_frames(timecode: str, rate: Fraction) -> int:
    """Frame number of a timecode such as 01:00:00:00. Drop-frame timecodes have a ";" in them."""
    if not timecode:
        return 0
    hours, minutes, whole, frames = map(int, re.split(r"[:;.]", timecode))
    base = round(rate)
    number = ((hours * 60 + minutes) * 60 + whole) * base + frames
    if re.search(r"[;.]", timecode) and rate.denominator != 1 and base % 30 == 0:
        total_minutes = hours * 60 + minutes
        number -= base // 15 * (total_minutes - total_minutes // 10)
    return number


def _is_drop(timecode: str) -> bool:
    return bool(re.search(r"[;.]", timecode))


def _size(parent: ET.Element, media: dict, rate: Fraction | None = None) -> None:
    details = _add(parent, "samplecharacteristics")
    if rate:
        _rate(details, rate)
    _add(details, "width", media["width"])
    _add(details, "height", media["height"])


def to_xml(name: str, timeline: dict, media: dict) -> bytes:
    """FCP7 XML for Premiere Pro. media: path, width, height, channels (0 when there is no sound),
    and optional audio_rate and timecode."""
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
                start = media.get("timecode", "")
                clock = _add(file, "timecode")
                _rate(clock, rate)
                _add(clock, "string", start or "00:00:00:00")
                _add(clock, "frame", timecode_frames(start, rate))
                _add(clock, "displayformat", "DF" if _is_drop(start) else "NDF")
                contents = _add(file, "media")
                _size(_add(contents, "video"), media, rate)
                if channels:
                    sound = _add(contents, "audio")
                    details = _add(sound, "samplecharacteristics")
                    _add(details, "depth", 16)
                    _add(details, "samplerate", media.get("audio_rate") or 48000)
                    _add(sound, "channelcount", channels)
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


_SEQUENCE_AUDIO = {32000: "32k", 44100: "44.1k", 48000: "48k", 88200: "88.2k", 96000: "96k"}


def resolve_url(path: str) -> str:
    """file:///D:/folder/name.mp4, the form that FCPXML uses."""
    if re.match(r"^[A-Za-z]:[\\/]", path):
        return f"file:///{path[0]}:{quote(PureWindowsPath(path).as_posix()[2:])}"
    return "file://" + quote(Path(path).as_posix())


def to_fcpxml(name: str, timeline: dict, media: dict) -> bytes:
    """FCPXML for DaVinci Resolve. Same media as to_xml.

    Resolve 21 does not find the sound of an FCP7 XML. Here, one clip holds picture and sound.
    """
    rate, length = Fraction(timeline["rate"]), total_frames(timeline)

    def time(frames: int) -> str:
        value = frames / rate
        return f"{value}s"

    clock = media.get("timecode", "")
    begin = timecode_frames(clock, rate)
    drop = "DF" if _is_drop(clock) else "NDF"
    file_name = PureWindowsPath(media["path"]).name
    sound = media.get("audio_rate") or 48000
    root = ET.Element("fcpxml", version="1.9")
    resources = _add(root, "resources")
    _add(
        resources,
        "format",
        id="r1",
        frameDuration=time(1),
        width=str(media["width"]),
        height=str(media["height"]),
    )
    asset = {
        "id": "r2",
        "name": file_name,
        "start": time(begin),
        "duration": time(timeline["length"]),
        "hasVideo": "1",
        "format": "r1",
        "videoSources": "1",
    }
    if media["channels"]:
        asset |= {
            "hasAudio": "1",
            "audioSources": "1",
            "audioChannels": str(min(2, media["channels"])),
            "audioRate": str(sound),
        }
    source = _add(resources, "asset", **asset)
    _add(source, "media-rep", kind="original-media", src=resolve_url(media["path"]))

    event = _add(_add(root, "library"), "event", name=name)
    sequence = _add(
        _add(event, "project", name=name),
        "sequence",
        format="r1",
        duration=time(length),
        tcStart="0s",
        tcFormat="NDF",
        audioLayout="stereo",
        audioRate=_SEQUENCE_AUDIO.get(sound, "48k"),
    )
    spine = _add(sequence, "spine")
    position = 0
    for clip in timeline["clips"]:
        frames = clip["out"] - clip["in"]
        _add(
            spine,
            "asset-clip",
            ref="r2",
            name=file_name,
            offset=time(position),
            start=time(begin + clip["in"]),
            duration=time(frames),
            format="r1",
            tcFormat=drop,
        )
        position += frames
    ET.indent(root)
    body = ET.tostring(root, encoding="unicode")
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n{body}\n'.encode()


def _srt_time(value: float) -> str:
    thousandths = round(value * 1000)
    hours, rest = divmod(thousandths, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    whole, rest = divmod(rest, 1000)
    return f"{hours:02}:{minutes:02}:{whole:02},{rest:03}"


SRT_LINE, SRT_LINES = 42, 2
# A caption on the screen for less than this is a flash that nobody can read.
SHORT_CUE_SECONDS = 1.0


def _readable(cues: list[dict]) -> list[dict]:
    """Join captions that only flash, and split long ones. Times inside a line are estimated."""
    joined: list[dict] = []
    for cue in cues:
        last = joined[-1] if joined else None
        if (
            last
            and last["end"] - last["start"] < SHORT_CUE_SECONDS
            and 0 <= cue["start"] - last["end"] <= SHORT_CUE_SECONDS
            and len(last["text"]) + 1 + len(cue["text"]) <= SRT_LINE * SRT_LINES
        ):
            joined[-1] = {**last, "end": cue["end"], "text": f"{last['text']} {cue['text']}"}
        else:
            joined.append(cue)
    result = []
    for cue in joined:
        parts = split_caption(cue["text"], SRT_LINE, SRT_LINES)
        letters, start = sum(map(len, parts)) or 1, cue["start"]
        for part in parts:
            end = start + (cue["end"] - cue["start"]) * len(part) / letters
            result.append({"start": start, "end": end, "text": part})
            start = end
    return result


def to_srt(timeline: dict, lines: list[dict]) -> str:
    return "\n".join(
        f"{number}\n{_srt_time(cue['start'])} --> {_srt_time(cue['end'])}\n{cue['text']}\n"
        for number, cue in enumerate(_readable(output_captions(timeline, lines)), start=1)
    )
