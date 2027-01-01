"""Keep the plan of the caption words, so the player and the finished video show the same.

Three things are kept for each project, in data/captions: what the pictures show (faces, light and
lines), where a vertical video looks, and the place of every word. A small edit reads only the new
pictures. Everything here can be deleted. It is then made again.
"""

import hashlib
import json
import os
from pathlib import Path

from core import vision
from core.video_clipper import plan_captions

# A higher number makes all plans new, for example after a change in core/captions.py.
VERSION = 2


def needed(timeline: dict) -> bool:
    return bool(timeline.get("captions")) and timeline.get("caption_style", "clean") != "clean"


def _key(*parts) -> str:
    return hashlib.sha256(json.dumps([VERSION, *parts], sort_keys=True).encode()).hexdigest()


def _video(path: str) -> list:
    info = os.stat(path)
    return [os.path.abspath(path), info.st_size, info.st_mtime_ns]


def _crop_key(video_path: str, timeline: dict) -> str:
    pieces = [[clip["in"], clip["out"]] for clip in timeline["clips"]]
    return _key(_video(video_path), timeline["rate"], pieces, timeline["shape"])


def _plan_key(video_path: str, timeline: dict, lines: list[dict]) -> str:
    said = [[line["start"], line["end"], line["text"], line.get("words")] for line in lines]
    style = [timeline.get("caption_style"), timeline.get("crop_x")]
    return _key(_crop_key(video_path, timeline), style, said)


def _read(path: Path, key: str) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if data["key"] == key else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _write(path: Path, data: dict) -> None:
    # Write next to it first. Then the player never reads half a file.
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_suffix(".new")
    new.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(new, path)


def saved(folder: Path, video_path: str, timeline: dict, lines: list[dict]) -> dict | None:
    """The plan of exactly this edit, or None when it is not there yet."""
    return _read(folder / "plan.json", _plan_key(video_path, timeline, lines))


def read_looks(folder: Path, video_path: str, rate: str) -> dict[int, dict]:
    """What is known about the pictures of this video. {} when there is nothing to use."""
    import numpy

    try:
        with numpy.load(folder / "looks.npz") as data:
            if str(data["key"]) != _key(_video(video_path), rate):
                return {}
            faces, first, found = data["faces"].tolist(), 0, {}
            rows = zip(data["frames"].tolist(), data["counts"].tolist(), strict=True)
            light, busy, text = data["light"], data["busy"], data["text"]
            cuts = data["cuts"].tolist()
            for number, (frame, count) in enumerate(rows):
                here = [tuple(face) for face in faces[first : first + count]]
                found[frame] = {
                    "faces": here,
                    "light": light[number],
                    "busy": busy[number],
                    "text": text[number],
                    "cut": cuts[number],
                }
                first += count
            return found
    except Exception:
        # A missing or broken file only means that the pictures are read again.
        return {}


def write_looks(folder: Path, video_path: str, rate: str, looks: dict[int, dict]) -> None:
    import numpy

    if not looks:
        return
    folder.mkdir(parents=True, exist_ok=True)
    frames = sorted(looks)
    faces = [face for frame in frames for face in looks[frame]["faces"]]
    new = folder / "looks.new.npz"
    numpy.savez_compressed(
        new,
        key=_key(_video(video_path), rate),
        frames=numpy.array(frames),
        counts=numpy.array([len(looks[frame]["faces"]) for frame in frames]),
        faces=numpy.array(faces, dtype=float).reshape(-1, 4),
        cuts=numpy.array([looks[frame]["cut"] for frame in frames]),
        light=numpy.stack([looks[frame]["light"] for frame in frames]),
        busy=numpy.stack([looks[frame]["busy"] for frame in frames]),
        text=numpy.stack([looks[frame]["text"] for frame in frames]),
    )
    os.replace(new, folder / "looks.npz")


def make(folder: Path, video_path: str, timeline: dict, lines: list[dict], report=None) -> dict:
    """The plan of this edit: words, size of the picture, and crops for a vertical video."""
    known = saved(folder, video_path, timeline, lines)
    if known:
        return known
    crops = None
    if timeline["shape"] != "source" and timeline.get("crop_x") is None:
        key = _crop_key(video_path, timeline)
        old = _read(folder / "crops.json", key)
        crops = old["crops"] if old else vision.follow_faces(video_path, timeline, report)
        if not old:
            _write(folder / "crops.json", {"key": key, "crops": crops})
    looks = read_looks(folder, video_path, timeline["rate"])
    before = len(looks)
    try:
        plan = plan_captions(video_path, timeline, lines, crops, looks, report)
    finally:
        # Also when the user cancels: what was read does not have to be read again.
        if len(looks) > before:
            write_looks(folder, video_path, timeline["rate"], looks)
    keys = ("text", "start", "until", "x", "y", "width", "size", "light", "dark", "still")
    # When a word has its color. Only the style "spotlight" has that.
    keys += ("on", "off") if plan["words"] and "on" in plan["words"][0] else ()
    words = [{key: _plain(word[key]) for key in keys} for word in plan["words"]]
    plan = {"words": words, "size": list(plan["size"]), "crops": crops}
    _write(folder / "plan.json", {"key": _plan_key(video_path, timeline, lines), **plan})
    return plan


def _plain(value):
    """A number that JSON knows, not one of numpy."""
    if isinstance(value, str | bool):
        return value
    return round(float(value), 4)
