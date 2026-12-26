"""The edit itself: an ordered list of pieces of the source video, in whole frames.

Every change, by hand or by the AI, goes through apply_op. It returns a new timeline and never
changes the one it was given, so undo is only a matter of keeping the old one.
"""

import textwrap
from copy import deepcopy
from fractions import Fraction

SHAPES = ("source", "vertical", "square")
MIN_CLIP_SECONDS = 0.4


class EditError(ValueError):
    """An edit that cannot be made, with a message that is safe to show the user."""


def new_timeline(rate: Fraction, seconds: float) -> dict:
    length = max(1, int(seconds * rate))
    return {
        "rate": f"{rate.numerator}/{rate.denominator}",
        "length": length,
        "next_id": 2,
        "clips": [{"id": 1, "in": 0, "out": length}],
        "captions": False,
        "shape": "source",
        "crop_x": None,
    }


def frame(timeline: dict, seconds: float) -> int:
    return min(timeline["length"], max(0, round(seconds * Fraction(timeline["rate"]))))


def seconds(timeline: dict, frames: int) -> float:
    return float(frames / Fraction(timeline["rate"]))


def total_frames(timeline: dict) -> int:
    return sum(clip["out"] - clip["in"] for clip in timeline["clips"])


def _shortest(timeline: dict) -> int:
    return max(1, round(MIN_CLIP_SECONDS * Fraction(timeline["rate"])))


def _find(timeline: dict, clip_id: int) -> int:
    for index, clip in enumerate(timeline["clips"]):
        if clip["id"] == clip_id:
            return index
    raise EditError("That piece is no longer in the edit.")


def _whole(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise EditError(f"{name} must be a whole number.")
    return value


def _new_clip(timeline: dict, start: int, end: int) -> dict:
    clip = {"id": timeline["next_id"], "in": start, "out": end}
    timeline["next_id"] += 1
    return clip


def _range(timeline: dict, op: dict) -> tuple[int, int]:
    start, end = _whole(op.get("in"), "in"), _whole(op.get("out"), "out")
    if not 0 <= start < end <= timeline["length"]:
        raise EditError("That part is outside the video.")
    return start, end


def _trim(timeline: dict, op: dict) -> None:
    clip = timeline["clips"][_find(timeline, op.get("clip"))]
    start, end = _range(
        timeline, {"in": op.get("in", clip["in"]), "out": op.get("out", clip["out"])}
    )
    if end - start < _shortest(timeline):
        raise EditError("A piece must be at least 0.4 seconds long.")
    clip.update({"in": start, "out": end})


def _split(timeline: dict, op: dict) -> None:
    index = _find(timeline, op.get("clip"))
    clip, at = timeline["clips"][index], _whole(op.get("at"), "at")
    shortest = _shortest(timeline)
    if at - clip["in"] < shortest or clip["out"] - at < shortest:
        raise EditError("Move the playhead further from the edge of the piece to split it.")
    timeline["clips"].insert(index + 1, _new_clip(timeline, at, clip["out"]))
    clip["out"] = at


def _delete(timeline: dict, op: dict) -> None:
    del timeline["clips"][_find(timeline, op.get("clip"))]


def _move(timeline: dict, op: dict) -> None:
    index, to = _find(timeline, op.get("clip")), _whole(op.get("to"), "to")
    if not 0 <= to < len(timeline["clips"]):
        raise EditError("There is no such position in the edit.")
    timeline["clips"].insert(to, timeline["clips"].pop(index))


def _remove(timeline: dict, op: dict) -> None:
    """Take a part of the source video out of every piece that contains it."""
    start, end = _range(timeline, op)
    shortest, kept = _shortest(timeline), []
    for clip in timeline["clips"]:
        if end <= clip["in"] or clip["out"] <= start:
            kept.append(clip)
            continue
        left, right = (clip["in"], start), (end, clip["out"])
        parts = [part for part in (left, right) if part[1] - part[0] >= shortest]
        for number, (first, last) in enumerate(parts):
            if number == 0:
                kept.append({**clip, "in": first, "out": last})
            else:
                kept.append(_new_clip(timeline, first, last))
    timeline["clips"] = kept


def _add(timeline: dict, op: dict) -> None:
    """Bring back a part of the source video, without repeating what is already there."""
    start, end = _range(timeline, op)
    missing = [(start, end)]
    for clip in timeline["clips"]:
        missing = [
            part
            for first, last in missing
            for part in ((first, min(last, clip["in"])), (max(first, clip["out"]), last))
            if part[0] < part[1]
        ]
    for first, last in missing:
        clips = timeline["clips"]
        before = next((clip for clip in clips if clip["out"] == first), None)
        after = next((clip for clip in clips if clip["in"] == last), None)
        if before:
            before["out"] = last
        elif after:
            after["in"] = first
        elif last - first >= _shortest(timeline):
            place = next((i for i, clip in enumerate(clips) if clip["in"] >= last), len(clips))
            clips.insert(place, _new_clip(timeline, first, last))


def _set(timeline: dict, op: dict) -> None:
    if "captions" in op:
        if not isinstance(op["captions"], bool):
            raise EditError("Captions can only be on or off.")
        timeline["captions"] = op["captions"]
    if "shape" in op:
        if op["shape"] not in SHAPES:
            raise EditError("Choose source, vertical or square.")
        timeline["shape"] = op["shape"]
    if "crop_x" in op:
        value = op["crop_x"]
        if value is not None and not (isinstance(value, int | float) and 0 <= value <= 1):
            raise EditError("The crop position must be between 0 and 1.")
        timeline["crop_x"] = value


def _keep_only(timeline: dict, op: dict) -> None:
    timeline["clips"] = []
    for part in op.get("parts") or []:
        _add(timeline, part)


OPS = {
    "trim": _trim,
    "split": _split,
    "delete": _delete,
    "move": _move,
    "remove": _remove,
    "add": _add,
    "keep_only": _keep_only,
    "set": _set,
}


def apply_op(timeline: dict, op: dict) -> dict:
    """Return a new timeline with one change made."""
    change = OPS.get(op.get("type")) if isinstance(op, dict) else None
    if change is None:
        raise EditError("Relent does not know that edit.")
    result = deepcopy(timeline)
    change(result, op)
    if not result["clips"]:
        raise EditError("This would leave nothing in the edit.")
    return result


def output_captions(timeline: dict, lines: list[dict]) -> list[dict]:
    """Move transcript lines from source time to the time they have in the finished edit."""
    cues, position = [], 0
    for clip in timeline["clips"]:
        for line in lines:
            start = max(clip["in"], frame(timeline, line["start"]))
            end = min(clip["out"], frame(timeline, line["end"]))
            # Skip a sliver: the words are not really heard there.
            if end - start >= max(
                1, 0.5 * (line["end"] - line["start"]) * Fraction(timeline["rate"])
            ):
                cues.append(
                    {
                        "start": seconds(timeline, position + start - clip["in"]),
                        "end": seconds(timeline, position + end - clip["in"]),
                        "text": line["text"].strip(),
                    }
                )
        position += clip["out"] - clip["in"]
    return cues


def split_caption(text: str, width: int, rows: int = 1) -> list[str]:
    """Split text into captions of about equal length, so no single word is left for the last one.

    Each caption has at most this many rows of this width. Rows are separated by a line break.
    """
    words = text.split()
    if not words:
        return [""]
    count = -(-len(" ".join(words)) // (width * rows))
    while True:
        share = len(" ".join(words)) / count
        parts: list[list[str]] = [[] for _ in range(count)]
        position = 0
        for word in words:
            parts[min(count - 1, int((position + len(word) / 2) / share))].append(word)
            position += len(word) + 1
        wrapped = [textwrap.wrap(" ".join(part), width) for part in parts if part]
        if all(len(lines) <= rows for lines in wrapped) or count >= len(words):
            return ["\n".join(lines) for lines in wrapped]
        count += 1
