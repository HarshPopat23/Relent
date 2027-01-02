"""The edit itself: an ordered list of pieces of the source video, in whole frames.

Every change, by hand or by the AI, goes through apply_op. It returns a new timeline and never
changes the one it was given, so undo is only a matter of keeping the old one.
"""

import textwrap
from copy import deepcopy
from fractions import Fraction

SHAPES = ("source", "vertical", "square")
# "clean" is one line at the bottom. The others are drawn by core/captions.py, core/spotlight.py
# and core/poster.py.
CAPTION_STYLES = ("clean", "big_small", "spotlight", "signature", "magazine", "marker", "script")
# The color of the word that is said, or of the large word. The first one is the usual one of
# "spotlight". The styles after it have their own usual color, see poster.LOOKS.
CAPTION_COLORS = ("yellow", "green", "white", "red")
# A zoom is a part of the source video with a kind and a size, see core/zoom.py. "angle" is what the
# user calls "Camera angles": the picture stays closer for a whole sentence.
ZOOM_KINDS = ("punch", "smooth", "push", "angle", "pull")
ZOOM_SIZES = {"punch": 1.25, "smooth": 1.25, "push": 1.18, "angle": 1.25, "pull": 1.3}
SMALLEST_ZOOM, BIGGEST_ZOOM = 1.05, 1.8
MAX_ZOOMS = 400
# How the picture looks, see core/color.py. "clean" only repairs what is wrong.
COLOR_LOOKS = ("clean", "warm", "cinema", "bright", "moody", "mono")
MIN_CLIP_SECONDS = 0.4
MAX_PARTS = 5000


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


def _new_clip(timeline: dict, start: int, end: int, like: dict | None = None) -> dict:
    """like: the piece that this one comes from. It keeps the color of that piece."""
    clip = {**(like or {}), "id": timeline["next_id"], "in": start, "out": end}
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
    timeline["clips"].insert(index + 1, _new_clip(timeline, at, clip["out"], clip))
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
                kept.append(_new_clip(timeline, first, last, clip))
    timeline["clips"] = kept


def _remove_parts(timeline: dict, op: dict) -> None:
    parts = op.get("parts")
    if not isinstance(parts, list) or not 0 < len(parts) <= MAX_PARTS:
        raise EditError("Choose the parts to cut.")
    for part in parts:
        _remove(timeline, part if isinstance(part, dict) else {})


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
    if "caption_style" in op:
        if op["caption_style"] not in CAPTION_STYLES:
            raise EditError("Relent does not have that caption style.")
        if op["caption_style"] != timeline.get("caption_style"):
            # Every style has its own usual color.
            timeline.pop("caption_color", None)
        timeline["caption_style"] = op["caption_style"]
    if "caption_color" in op:
        if op["caption_color"] not in CAPTION_COLORS:
            raise EditError("Choose yellow, green, white or red.")
        timeline["caption_color"] = op["caption_color"]
    if "shape" in op:
        if op["shape"] not in SHAPES:
            raise EditError("Choose source, vertical or square.")
        timeline["shape"] = op["shape"]
    if "crop_x" in op:
        value = op["crop_x"]
        if value is not None and not (isinstance(value, int | float) and 0 <= value <= 1):
            raise EditError("The crop position must be between 0 and 1.")
        timeline["crop_x"] = value


def _zoom(timeline: dict, op: dict, old: dict) -> dict:
    """The zoom that this change asks for. old: the values that the change does not name."""
    start, end = _range(timeline, {**old, **op})
    if end - start < _shortest(timeline):
        raise EditError("A zoom must be at least 0.4 seconds long.")
    kind = op.get("kind", old.get("kind", "smooth"))
    if kind not in ZOOM_KINDS:
        raise EditError("Relent does not have that zoom.")
    usual = old["size"] if kind == old.get("kind") else ZOOM_SIZES[kind]
    size = op.get("size", usual)
    if isinstance(size, bool) or not isinstance(size, int | float):
        raise EditError("The size of a zoom must be a number.")
    if not SMALLEST_ZOOM <= size <= BIGGEST_ZOOM:
        raise EditError("A zoom can be from 105% to 180%.")
    zoom = {"in": start, "out": end, "kind": kind, "size": round(float(size), 2)}
    # The one person this zoom is for: the place from left (0) to right (1). None is everybody.
    who = op.get("who", old.get("who"))
    if who is not None:
        if isinstance(who, bool) or not isinstance(who, int | float) or not 0 <= who <= 1:
            raise EditError("Choose the person for this zoom.")
        zoom["who"] = round(float(who), 3)
    return zoom


def _save_zooms(timeline: dict, zooms: list[dict]) -> None:
    zooms = sorted(zooms, key=lambda zoom: zoom["in"])
    if len(zooms) > MAX_ZOOMS:
        raise EditError("These are too many zooms.")
    for zoom, after in zip(zooms, zooms[1:], strict=False):
        if after["in"] < zoom["out"]:
            raise EditError("Two zooms cannot be at the same place.")
    timeline["zooms"] = zooms


def _find_zoom(timeline: dict, zoom_id) -> dict:
    for zoom in timeline.get("zooms", []):
        if zoom["id"] == zoom_id:
            return zoom
    raise EditError("That zoom is no longer in the edit.")


def _zoom_add(timeline: dict, op: dict) -> None:
    """Add one zoom. It gets shorter when another zoom is in the way."""
    others, new = timeline.get("zooms", []), _zoom(timeline, op, {})
    if any(zoom["in"] <= new["in"] < zoom["out"] for zoom in others):
        raise EditError("There is a zoom at this place already.")
    after = [zoom["in"] for zoom in others if zoom["in"] > new["in"]]
    new["out"] = min([new["out"], *after])
    new = _zoom(timeline, new, {})
    _save_zooms(timeline, [*others, {"id": timeline["next_id"], **new}])
    timeline["next_id"] += 1


def _zoom_edit(timeline: dict, op: dict) -> None:
    old = _find_zoom(timeline, op.get("zoom"))
    others = [zoom for zoom in timeline["zooms"] if zoom["id"] != old["id"]]
    _save_zooms(timeline, [*others, {"id": old["id"], **_zoom(timeline, op, old)}])


def _zoom_remove(timeline: dict, op: dict) -> None:
    old = _find_zoom(timeline, op.get("zoom"))
    timeline["zooms"] = [zoom for zoom in timeline["zooms"] if zoom["id"] != old["id"]]


def _zoom_all(timeline: dict, op: dict) -> None:
    """Put these zooms in the place of all zooms. An empty list takes all of them away."""
    new = op.get("zooms")
    if not isinstance(new, list) or not all(isinstance(zoom, dict) for zoom in new):
        raise EditError("Choose the zooms.")
    first = timeline["next_id"]
    zooms = [{"id": first + i, **_zoom(timeline, zoom, {})} for i, zoom in enumerate(new)]
    _save_zooms(timeline, zooms)
    timeline["next_id"] += len(zooms)


def _color(timeline: dict, op: dict) -> None:
    """The color of the whole edit, or of one piece ("clip"). "look" None takes the color away."""
    look = op.get("look")
    if look is None:
        color = None
    elif look not in COLOR_LOOKS:
        raise EditError("Relent does not have that color look.")
    else:
        color = {"look": look}
        for name, usual, least, most in (
            ("strength", 75, 0, 100),
            ("warmth", 0, -50, 50),
            ("light", 0, -50, 50),
        ):
            value = op.get(name, usual)
            if isinstance(value, bool) or not isinstance(value, int) or not least <= value <= most:
                raise EditError(f"The {name} must be a whole number from {least} to {most}.")
            color[name] = value
    if op.get("clip") is None:
        for clip in timeline["clips"]:
            clip.pop("color", None)
        timeline["color"] = color
    else:
        timeline["clips"][_find(timeline, op["clip"])]["color"] = color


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
    "remove_parts": _remove_parts,
    "add": _add,
    "keep_only": _keep_only,
    "set": _set,
    "zoom_add": _zoom_add,
    "zoom_edit": _zoom_edit,
    "zoom_remove": _zoom_remove,
    "zoom_all": _zoom_all,
    "color": _color,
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


def part_of(timeline: dict, start: int, frames: int) -> dict:
    """A few seconds of the edit, from this frame of the finished edit. Used for a preview."""
    start = max(0, min(start, total_frames(timeline) - frames))
    result, position = deepcopy(timeline), 0
    result["clips"] = []
    for clip in timeline["clips"]:
        first = max(clip["in"], clip["in"] + start - position)
        last = min(clip["out"], clip["in"] + start + frames - position)
        if first < last:
            result["clips"].append({**clip, "in": first, "out": last})
        position += clip["out"] - clip["in"]
    return result


def spoken_lines(timeline: dict, lines: list[dict]) -> list[dict]:
    """The lines that are mostly heard: line number, frames in the finished edit, source parts,
    and the first frame of each part in the finished edit (places).

    A line can go through several pieces, for example when an "um" was cut out of it.
    """
    times = [(frame(timeline, line["start"]), frame(timeline, line["end"])) for line in lines]
    found: list[dict] = []
    earlier: dict[int, dict] = {}
    position, last = 0, None
    for clip in timeline["clips"]:
        goes_on = last is not None and clip["in"] >= last
        current: dict[int, dict] = {}
        for number, (first, end) in enumerate(times):
            start, stop = max(clip["in"], first), min(clip["out"], end)
            if stop <= start:
                continue
            entry = earlier.get(number) if goes_on else None
            if entry is None:
                entry = {"line": number, "start": position + start - clip["in"], "parts": []}
                entry["places"] = []
                found.append(entry)
            entry["end"] = position + stop - clip["in"]
            entry["parts"].append((start, stop))
            entry["places"].append(position + start - clip["in"])
            current[number] = entry
        # A piece between two lines does not end a line that goes on after it.
        earlier, last = ({**earlier, **current} if goes_on else current), clip["out"]
        position += clip["out"] - clip["in"]

    def is_heard(entry: dict) -> bool:
        number, parts = entry["line"], entry["parts"]
        words = lines[number].get("words")
        if words:
            return 2 * len(_words_in(timeline, words, parts)) >= len(words)
        first, end = times[number]
        return 2 * sum(stop - start for start, stop in parts) >= end - first

    # Skip a sliver: the words are not really heard there.
    return [entry for entry in found if is_heard(entry)]


def word_moment(start: float, end: float) -> float:
    """A second in which this word is surely heard.

    The end of a word is not exact: a full stop can come late, in the pause after the word.
    """
    return min((start + end) / 2, start + 0.15)


def _words_in(timeline: dict, words: list, parts: list[tuple[int, int]]) -> list:
    """The words that are heard in these source parts."""
    rate = Fraction(timeline["rate"])
    return [
        word
        for word in words
        if any(first <= word_moment(word[0], word[1]) * rate <= last for first, last in parts)
    ]


def _text_in(timeline: dict, line: dict, parts: list[tuple[int, int]]) -> str:
    """The words of a line that are still in the edit. All of them when it has no word times."""
    text = line["text"].strip()
    if not line.get("words"):
        return text
    said = [word for _, _, word in _words_in(timeline, line["words"], parts)]
    if not said or len(said) == len(line["words"]):
        return text
    result = " ".join(said)
    return result[0].upper() + result[1:] if text[0].isupper() else result


def half_heard(timeline: dict, line: dict, parts: list[tuple[int, int]]) -> tuple[str, str] | None:
    """(heard words, lost words) of a line that lost some of its words. None when all are there."""
    words = line.get("words")
    if not words:
        return None
    said = _words_in(timeline, words, parts)
    if len(said) == len(words):
        return None
    lost = [word for word in words if word not in said]
    return " ".join(word[2] for word in said), " ".join(word[2] for word in lost)


def output_captions(timeline: dict, lines: list[dict]) -> list[dict]:
    """Move transcript lines from source time to the time they have in the finished edit."""
    return [
        {
            "start": seconds(timeline, entry["start"]),
            "end": seconds(timeline, entry["end"]),
            "text": _text_in(timeline, lines[entry["line"]], entry["parts"]),
        }
        for entry in spoken_lines(timeline, lines)
    ]


def lines_in(timeline: dict, part: dict, lines: list[dict]) -> list[dict]:
    """The lines of a part of the edit, only with the words that are heard in that part.

    Else a preview in the middle of a long sentence has no caption: most of the line is not there.
    """
    pieces, found = [(clip["in"], clip["out"]) for clip in part["clips"]], []
    for number in sorted({entry["line"] for entry in spoken_lines(timeline, lines)}):
        words = _words_in(part, _words_of(lines[number]), pieces)
        if words:
            text = " ".join(word[2] for word in words)
            found.append({"start": words[0][0], "end": words[-1][1], "text": text, "words": words})
    return found


def _words_of(line: dict) -> list:
    """(start, end, word) of a line. Times are estimated from the letters when they are not saved."""
    if line.get("words"):
        return line["words"]
    words = line["text"].split()
    letters, start, found = sum(map(len, words)) or 1, line["start"], []
    for word in words:
        end = start + (line["end"] - line["start"]) * len(word) / letters
        found.append([start, end, word])
        start = end
    return found


def output_words(timeline: dict, lines: list[dict]) -> list[dict]:
    """Every word that is heard, with the seconds it has in the finished edit, and its line.

    It has the same words as output_captions, so both caption styles say the same.
    """
    rate, found = Fraction(timeline["rate"]), []
    for entry in spoken_lines(timeline, lines):
        places = list(zip(entry["parts"], entry["places"], strict=True))
        for start, end, text in _words_of(lines[entry["line"]]):
            moment = word_moment(start, end) * rate
            place = next(((p, at) for p, at in places if p[0] <= moment <= p[1]), None)
            if place is None:
                continue
            (first, last), at = place
            begin = min(max(start * rate, first), last)
            finish = min(max(end * rate, begin), last)
            found.append(
                {
                    "start": float((at + begin - first) / rate),
                    "end": float((at + finish - first) / rate),
                    "text": text.strip(),
                    "line": entry["line"],
                }
            )
    return [word for word in found if word["text"]]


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
