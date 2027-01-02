"""Keep the plan of captions and zooms, so the player and the finished video show the same.

Three things are kept for each project, in data/captions: what the pictures show (faces, light and
lines), where a vertical video looks, and the plan: the place of every word, and what the zooms do. A small edit reads only the new
pictures. Everything here can be deleted. It is then made again.
"""

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path

from core import poster, vision
from core.video_clipper import plan_all

# A higher number makes all plans new, for example after a change in core/captions.py.
VERSION = 5
# The same for what the pictures show. To read them again takes the longest.
LOOKS_VERSION = 4


def needed(timeline: dict) -> bool:
    """True when the player has to ask for a plan. Clean captions alone do not need one."""
    return bool(timeline.get("zooms")) or _styled(timeline)


def _styled(timeline: dict) -> bool:
    return bool(timeline.get("captions")) and timeline.get("caption_style", "clean") != "clean"


def _key(*parts, version: int = VERSION) -> str:
    return hashlib.sha256(json.dumps([version, *parts], sort_keys=True).encode()).hexdigest()


def _video(path: str) -> list:
    info = os.stat(path)
    return [os.path.abspath(path), info.st_size, info.st_mtime_ns]


def _crop_key(video_path: str, timeline: dict) -> str:
    pieces = [[clip["in"], clip["out"]] for clip in timeline["clips"]]
    return _key(_video(video_path), timeline["rate"], pieces, timeline["shape"])


def _plan_key(video_path: str, timeline: dict, lines: list[dict]) -> str:
    said = [[line["start"], line["end"], line["text"], line.get("words")] for line in lines]
    style = [
        timeline["captions"] and timeline.get("caption_style", "clean"),
        timeline.get("crop_x"),
    ]
    style.append(timeline.get("zooms", []))
    if style[0] == "spotlight":
        # Its phrases changed once: they do not mix two sentences any more.
        style.append("sentences")
    if style[0] in poster.LOOKS:
        # Here the plan also has the colors. "one place": the words do not jump any more.
        style += [poster.color_of(timeline), "one place"]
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


def _looks_key(video_path: str, rate: str) -> str:
    return _key(_video(video_path), rate, version=LOOKS_VERSION)


def read_looks(folder: Path, video_path: str, rate: str) -> dict[int, dict]:
    """What is known about the pictures of this video. {} when there is nothing to use."""
    import numpy

    try:
        with numpy.load(folder / "looks.npz") as data:
            if str(data["key"]) != _looks_key(video_path, rate):
                return {}
            faces, first, found = data["faces"].tolist(), 0, {}
            rows = zip(data["frames"].tolist(), data["counts"].tolist(), strict=True)
            light, busy, text = data["light"], data["busy"], data["text"]
            cuts, cameras = data["cuts"].tolist(), data["cameras"].tolist()
            # Lists of boxes: how many each picture has, and all of them in one row.
            more = {
                name: (iter(data[f"{name}_counts"].tolist()), iter(data[name].tolist()))
                for name in ("far", "lines")
            }
            for number, (frame, count) in enumerate(rows):
                here = [tuple(face) for face in faces[first : first + count]]
                found[frame] = {
                    "faces": here,
                    "light": light[number],
                    "busy": busy[number],
                    "text": text[number],
                    "cut": cuts[number],
                    "camera": cameras[number],
                }
                for name, (counts, boxes) in more.items():
                    found[frame][name] = [tuple(next(boxes)) for _ in range(next(counts))]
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
    more = {}
    for name in ("far", "lines"):
        boxes = [looks[frame].get(name, []) for frame in frames]
        more[f"{name}_counts"] = numpy.array([len(here) for here in boxes])
        every = [box for here in boxes for box in here]
        more[name] = numpy.array(every, dtype=float).reshape(-1, 4)
    new = folder / "looks.new.npz"
    numpy.savez_compressed(
        new,
        key=_looks_key(video_path, rate),
        frames=numpy.array(frames),
        counts=numpy.array([len(looks[frame]["faces"]) for frame in frames]),
        faces=numpy.array(faces, dtype=float).reshape(-1, 4),
        cuts=numpy.array([looks[frame]["cut"] for frame in frames]),
        cameras=numpy.array([looks[frame].get("camera", looks[frame]["cut"]) for frame in frames]),
        **more,
        light=numpy.stack([looks[frame]["light"] for frame in frames]),
        busy=numpy.stack([looks[frame]["busy"] for frame in frames]),
        text=numpy.stack([looks[frame]["text"] for frame in frames]),
    )
    os.replace(new, folder / "looks.npz")


def crops_of(folder: Path, video_path: str, timeline: dict, report=None) -> list | None:
    """Where a vertical or square video looks. None when the user chose it, or for the whole picture."""
    if timeline["shape"] == "source" or timeline.get("crop_x") is not None:
        return None
    key = _crop_key(video_path, timeline)
    old = _read(folder / "crops.json", key)
    if old:
        return old["crops"]
    crops = vision.follow_faces(video_path, timeline, report)
    _write(folder / "crops.json", {"key": key, "crops": crops})
    return crops


def speakers_of(folder: Path, video_path: str, timeline: dict, looks: dict, report=None) -> list:
    """Who speaks when, in pictures of several people, see vision.speakers."""
    key = _key(_crop_key(video_path, {**timeline, "shape": "source"}), "speakers")
    data = _read(folder / "speakers.json", key)
    if data is None:
        data = {"key": key, "parts": vision.speakers(video_path, timeline, looks, report)}
        _write(folder / "speakers.json", data)
    return data["parts"]


@contextmanager
def open_looks(folder: Path, video_path: str, rate: str):
    """What is known about the pictures. What is added is saved, also when the user cancels."""
    looks = read_looks(folder, video_path, rate)
    before = len(looks)
    try:
        yield looks
    finally:
        if len(looks) > before:
            write_looks(folder, video_path, rate, looks)


def make(folder: Path, video_path: str, timeline: dict, lines: list[dict], report=None) -> dict:
    """The plan of this edit: words, size of the picture, crops for a vertical video, and moves."""
    known = saved(folder, video_path, timeline, lines)
    if known:
        return known
    crops = crops_of(folder, video_path, timeline, report)
    with open_looks(folder, video_path, timeline["rate"]) as looks:
        plan = plan_all(video_path, timeline, lines, crops, looks, report)
    keys = ("text", "start", "until", "x", "y", "width", "size", "light", "dark", "still")
    # When a word has its color. Only the style "spotlight" has that.
    keys += ("on", "off") if plan["words"] and "on" in plan["words"][0] else ()
    # Letters and colors, in the styles of core/poster.py.
    more = [
        key
        for key in ("font", "ink", "glow", "key", "path")
        if plan["words"] and key in plan["words"][0]
    ]
    words = [
        {key: _plain(word[key]) for key in keys} | {key: word[key] for key in more}
        for word in plan["words"]
    ]
    plan = {"words": words, "size": list(plan["size"]), "crops": crops, "moves": plan["moves"]}
    _write(folder / "plan.json", {"key": _plan_key(video_path, timeline, lines), **plan})
    return plan


def _plain(value):
    """A number that JSON knows, not one of numpy."""
    if isinstance(value, str | bool):
        return value
    return round(float(value), 4)
