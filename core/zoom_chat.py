"""Zoom requests in the chat: "zoom when he says important", "remove the second zoom".

These commands are short and clear, so no AI model has to guess. wanted() finds the part of a
request that is about zooms. plan_zooms() makes edits for the review, like the other edits.
"""

import re
from fractions import Fraction

from core import zoom
from core.timeline import ZOOM_KINDS, ZOOM_SIZES, seconds

_ZOOM = re.compile(r"\b(?:zoom(?:s|ed|ing)?|punch[- ]?ins?|push[- ]?ins?|camera angles?)\b", re.I)
_NUMBERS = {
    word: number
    for number, words in enumerate(
        (
            "first 1st one",
            "second 2nd two",
            "third 3rd three",
            "fourth 4th four",
            "fifth 5th five",
            "sixth 6th six",
            "seventh 7th seven",
            "eighth 8th eight",
            "ninth 9th nine",
            "tenth 10th ten",
        ),
        start=1,
    )
    for word in words.split()
}
_ORDER = "|".join(word for word in _NUMBERS)
_WHICH = re.compile(
    rf"\b(?P<word>{_ORDER}|last|\d+(?:st|nd|rd|th))\s+(?:\w+\s+)?zoom\b|\bzoom\s+(?:number\s+|no\.?\s*|#\s*)?"
    rf"(?P<number>\d{{1,3}}|{_ORDER})\b(?!\s*(?:%|percent|seconds?|secs?|s\b|minutes?|:|times?))",
    re.I,
)
_OFF = re.compile(
    r"\b(?:remove|delete|drop|clear|cancel|undo|take out|get rid of|turn off|no|without|stop)\b",
    re.I,
)
_CHANGE = re.compile(r"\b(?:make|change|turn|set)\b", re.I)
_MORE = re.compile(r"\b(?:stronger|bigger|closer|more|harder|nearer)\b", re.I)
_LESS = re.compile(r"\b(?:softer|smaller|weaker|less|gentler|subtler|lighter)\b", re.I)
_KINDS = (
    ("pull", re.compile(r"\b(?:pull(?:ing)?(?: back| out)?|zoom(?:ing)? out|open up)\b", re.I)),
    ("push", re.compile(r"\b(?:slow(?:ly)?|push(?:[- ]?ins?)?|gradual(?:ly)?)\b", re.I)),
    ("smooth", re.compile(r"\b(?:smooth(?:ly)?|glide|soft(?:ly)?)\b", re.I)),
    (
        "punch",
        re.compile(
            r"\b(?:punch(?:[- ]?ins?)?|quick(?:ly)?|fast|sudden(?:ly)?|hard|instant)\b", re.I
        ),
    ),
    (
        "angle",
        re.compile(r"\bcamera angles?\b|\bangles?\b|\blike (?:two|three|several) cameras\b", re.I),
    ),
)
# What was said: after "says", or in quotes.
_SAID = re.compile(
    r"\b(?:says?|said|saying|mentions?|mentioned|talks? about|(?:on|at) the (?:words?|phrase|part))\s+"
    r"(?:the\s+(?:words?|phrase)\s+)?[\"'\u201c\u2018]?(?P<text>[^\"\u201c\u201d]+?)[\"'\u201d\u2019]?\s*[.!?]*$",
    re.I,
)
_QUOTED = re.compile(
    r"[\"\u201c](?P<text>[^\"\u201c\u201d]+)[\"\u201d]|(?<!\w)'(?P<other>[^']+)'(?!\w)"
)
# "zoom in on important": perhaps a word that is said, perhaps something in the picture.
_ON = re.compile(r"\bzoom(?:ing)?\s+(?:in\s+)?on\s+(?:the\s+)?(?P<text>.+?)\s*[.!?]*$", re.I)
_PERSON = re.compile(
    r"\b(?:speakers?|faces?|person|people|him|her|me|them|man|woman|guy|host|guest)\b", re.I
)
_START = re.compile(r"\b(?:at|in|from) the (?:very )?(?:start|beginning|opening|intro)\b", re.I)
_TIME = re.compile(
    r"\b(?:at|from|on)\s+(?:second\s+)?(?:(?P<minutes>\d{1,3}):(?P<seconds>\d{2})\b"
    r"|(?P<only>\d{1,4}(?:\.\d+)?)\s*(?:seconds?|secs?|s\b)|(?P<minute>\d{1,3})\s*(?:minutes?|mins?)\b)",
    re.I,
)
_FIRST_ONLY = re.compile(r"\b(?:the )?first time\b|\bonce\b", re.I)
_TAIL = re.compile(
    r"\s*(?:,?\s*(?:please|only once|once|the first time|every time|each time|with a .{0,20}zoom|"
    r"(?:slowly|quickly|smoothly)))+\s*[.!?]*$",
    re.I,
)
# A zoom on one word is at least this long for the eye, in seconds.
LONG = {"punch": 1.4, "smooth": 2.2, "push": 4.0, "angle": 3.0, "pull": 3.0}
# So many places of one word are enough.
MOST = 12


def wanted(request: str) -> bool:
    return bool(_ZOOM.search(request)) and not re.search(
        r"(?i)\bzoom (?:call|meeting|link|app)\b", request
    )


def _plain(text: str) -> str:
    return re.sub(r"[^\w%]+", "", text.replace("\u2019", "'")).lower()


def _kind(request: str) -> str | None:
    return next((kind for kind, words in _KINDS if words.search(request)), None)


def _name(timeline: dict, one: dict, number: int) -> str:
    at = seconds(timeline, _edit_frame(timeline, one["in"]))
    return f"zoom {number} ({_clock(at)})"


def _clock(at: float) -> str:
    return f"{int(at) // 60}:{int(at) % 60:02}"


def _edit_frame(timeline: dict, number: int) -> int:
    """The frame of the finished edit for a frame of the source. The nearest one when it is cut."""
    position = 0
    for clip in timeline["clips"]:
        if clip["in"] <= number < clip["out"]:
            return position + number - clip["in"]
        position += clip["out"] - clip["in"]
    return 0


def in_edit(timeline: dict) -> list[dict]:
    """The zooms that are seen, in the order of the edit: "the second zoom" is the second here."""
    found = []
    for clip in timeline["clips"]:
        for one in timeline.get("zooms", []):
            if one["in"] < clip["out"] and one["out"] > clip["in"] and one not in found:
                found.append(one)
    return found


def _edit(op: dict, label: str, reason: str = "You asked for it.") -> dict:
    return {"op": op, "label": label, "reason": reason}


def _spoken_places(timeline: dict, lines: list[dict], phrase: str) -> list[dict]:
    """{"start", "ends"} in seconds of the source, for every time that this is said in the edit."""
    asked = [_plain(word) for word in phrase.split() if _plain(word)]
    words = zoom.heard_words(timeline, lines)
    said = [_plain(word["text"]) for word in words]
    found = []
    for number in range(len(said) - len(asked) + 1 if asked else 0):
        here = said[number : number + len(asked)]
        same = here == asked or (
            len(asked) == 1 and len(asked[0]) > 3 and here[0] in {asked[0] + "s", asked[0] + "'s"}
        )
        if same and words[number]["run"] == words[number + len(asked) - 1]["run"]:
            last = words[number + len(asked) - 1]
            ends = [one for one in zoom._ends_after(words, number) if one[0] >= last["end"] - 0.01]
            found.append({"start": words[number]["start"], "said": last["end"], "ends": ends})
    return found


def _block(
    timeline: dict, kind: str, start: float, said: float, ends: list[tuple[float, int]]
) -> tuple[int, int]:
    """First and last frame for a zoom on words that are said from start to said."""
    rate = Fraction(timeline["rate"])
    least, most = LONG[kind], zoom.LENGTHS[kind][1]
    lead = 0.3 if kind == "smooth" else 0.04
    begin = max(0.0, start - lead)
    fits = [(end, quality) for end, quality in ends if least <= end - begin <= most]
    # After a sentence or a comma. Only when there is none, at a short rest.
    good = [end for end, quality in fits if quality] or [end for end, _ in fits]
    end = good[0] if good else max(said + 0.2, begin + least)
    return round(begin * rate), min(timeline["length"], round(end * rate))


def _free(
    timeline: dict, taken: list[tuple[int, int]], first: int, last: int
) -> tuple[int, int] | None:
    """The part of this block where no zoom is yet, or None when that is too short."""
    others = [(one["in"], one["out"]) for one in timeline.get("zooms", [])] + taken
    if any(start <= first < end for start, end in others):
        return None
    last = min([last, *(start for start, _ in others if start > first)])
    return (first, last) if last - first >= Fraction(timeline["rate"]) / 2 else None


def plan_zooms(request: str, timeline: dict, lines: list[dict], automatic) -> tuple[list, str]:
    """(edits, reply) for a request about zooms.

    automatic(kind, often): the zooms that Relent would choose by itself. It reads the pictures, so
    it is only called when the request needs it.
    """
    text = request.strip()
    now, kind = in_edit(timeline), _kind(text)
    which = _WHICH.search(text)
    time, quoted = _TIME.search(text), _QUOTED.search(text)
    said = _SAID.search(_TAIL.sub("", text))
    off = _OFF.search(text)
    if (
        which
        and not (said or time or quoted)
        and (off or _CHANGE.search(text) or _MORE.search(text))
    ):
        return _one(text, timeline, now, which, kind if _CHANGE.search(text) else None, bool(off))
    if off and not (said or time or quoted or _START.search(text)):
        if not timeline.get("zooms"):
            return [], "There is no zoom in this edit."
        count = len(timeline["zooms"])
        plural = "s" if count > 1 else ""
        return [_edit({"type": "zoom_all", "zooms": []}, f"Remove {count} zoom{plural}")], ""
    if said or quoted:
        phrase = quoted and (quoted["text"] or quoted["other"]) or said["text"]
        return _on_words(text, timeline, lines, phrase.strip(" .,!?"), kind or "punch", bool(off))
    if time or _START.search(text):
        at = _seconds_of(time) if time else 0.0
        return _at_time(timeline, at, kind or "smooth", bool(off), now)
    on = _ON.search(_TAIL.sub("", text))
    if on and not _PERSON.search(on["text"]):
        return _on_words(text, timeline, lines, on["text"].strip(" .,!?"), kind or "punch", False)
    if (
        (_MORE.search(text) or _LESS.search(text))
        and now
        and re.search(r"(?i)\bzooms\b|\ball\b", text)
    ):
        if not re.search(r"(?i)\bmore zooms\b|\b(?:less|fewer) zooms\b", text):
            return _resize(timeline, now, 1 if _MORE.search(text) else -1)
    often = "many" if re.search(r"(?i)\b(?:many|more|lots?|often)\b", text) else "normal"
    often = "few" if re.search(r"(?i)\b(?:few|fewer|less|some)\b", text) else often
    new = automatic(kind or "auto", often)
    if not new:
        return [], "I found no good place for a zoom: it needs a face and some speech."
    label = f"Add {len(new)} zoom{'s' if len(new) > 1 else ''} at the words that matter"
    if timeline.get("zooms"):
        label += f", in the place of the {len(timeline['zooms'])} that are there"
    return [
        _edit({"type": "zoom_all", "zooms": new}, label)
    ], "You can move or delete each one on the timeline."


def _one(text, timeline, now, which, kind, off) -> tuple[list, str]:
    """Remove or change one zoom: "the second zoom", "zoom 3", "the last zoom"."""
    word = (which["word"] or which["number"]).lower()
    number = len(now) if word == "last" else _NUMBERS.get(word) or int(re.sub(r"\D", "", word))
    if not now:
        return [], "There is no zoom in this edit."
    if not 1 <= number <= len(now):
        return [], f"This edit has {len(now)} zoom{'s' if len(now) > 1 else ''}."
    one = now[number - 1]
    name = _name(timeline, one, number)
    if off:
        return [_edit({"type": "zoom_remove", "zoom": one["id"]}, f"Remove {name}")], ""
    op = {"type": "zoom_edit", "zoom": one["id"]}
    if _MORE.search(text) or _LESS.search(text):
        size = _step(one["size"], 1 if _MORE.search(text) else -1)
        label = (
            f"Make {name} {'stronger' if size > one['size'] else 'softer'}: {round(size * 100)}%"
        )
        return [_edit({**op, "size": size}, label)], ""
    if kind in ZOOM_KINDS and kind != one["kind"]:
        return [_edit({**op, "kind": kind}, f"Change {name} to {NAMES[kind]}")], ""
    return (
        [],
        f"I found {name}, but not what to change. Say “remove”, “stronger”, “softer” or a kind.",
    )


NAMES = {
    "punch": "Punch",
    "smooth": "Smooth",
    "push": "Slow push",
    "angle": "Camera angle",
    "pull": "Pull back",
}


def _step(size: float, way: int) -> float:
    return round(min(1.6, max(1.06, 1 + (size - 1) * (1.5 if way > 0 else 0.65))), 2)


def _resize(timeline: dict, now: list[dict], way: int) -> tuple[list, str]:
    new = [
        {key: one[key] for key in ("in", "out", "kind")} | {"size": _step(one["size"], way)}
        for one in timeline["zooms"]
    ]
    word = "stronger" if way > 0 else "softer"
    return [_edit({"type": "zoom_all", "zooms": new}, f"Make all {len(now)} zooms {word}")], ""


def _on_words(text, timeline, lines, phrase, kind, off) -> tuple[list, str]:
    places = _spoken_places(timeline, lines, phrase)
    if not places:
        return (
            [],
            f"I did not hear “{phrase}” in your edit, so I added no zoom. Check the spelling.",
        )
    if off:
        rate = Fraction(timeline["rate"])
        edits = []
        for number, one in enumerate(in_edit(timeline), start=1):
            if any(one["in"] <= (place["start"] + 0.1) * rate < one["out"] for place in places):
                op = {"type": "zoom_remove", "zoom": one["id"]}
                edits.append(
                    _edit(
                        op, f"Remove {_name(timeline, one, number)}", f"“{phrase}” is said there."
                    )
                )
        return edits, "" if edits else f"There is no zoom where “{phrase}” is said."
    if _FIRST_ONLY.search(text):
        places = places[:1]
    edits, taken, full = [], [], 0
    for place in places[:MOST]:
        block = _block(timeline, kind, place["start"], place["said"], place["ends"])
        block = _free(timeline, taken, *block)
        if block is None:
            full += 1
            continue
        taken.append(block)
        at = _clock(
            seconds(
                timeline, _edit_frame(timeline, round(place["start"] * Fraction(timeline["rate"])))
            )
        )
        op = {
            "type": "zoom_add",
            "in": block[0],
            "out": block[1],
            "kind": kind,
            "size": ZOOM_SIZES[kind],
        }
        edits.append(
            _edit(op, f"{NAMES[kind]} on “{phrase}” at {at}", f"“{phrase}” is said there.")
        )
    notes = []
    if full:
        notes.append(f"{full} place{'s have' if full > 1 else ' has'} a zoom already.")
    if len(places) > MOST:
        notes.append(f"It is said {len(places)} times. These are the first {MOST}.")
    return edits, " ".join(notes)


def _seconds_of(time: re.Match) -> float:
    if time["only"]:
        return float(time["only"])
    if time["minute"]:
        return int(time["minute"]) * 60.0
    return int(time["minutes"]) * 60.0 + int(time["seconds"])


def _at_time(timeline, at: float, kind, off, now) -> tuple[list, str]:
    rate = Fraction(timeline["rate"])
    left, source, clip_end = round(at * rate), None, 0
    for clip in timeline["clips"]:
        if left < clip["out"] - clip["in"]:
            source, clip_end = clip["in"] + left, clip["out"]
            break
        left -= clip["out"] - clip["in"]
    if source is None:
        return [], "Your edit is shorter than that."
    if off:
        for number, one in enumerate(now, start=1):
            if one["in"] <= source + rate / 2 and source - rate / 2 < one["out"]:
                op = {"type": "zoom_remove", "zoom": one["id"]}
                return [_edit(op, f"Remove {_name(timeline, one, number)}")], ""
        return [], f"There is no zoom at {_clock(at)}."
    block = _free(timeline, [], source, min(clip_end, source + round(LONG[kind] * rate)))
    if block is None:
        return (
            [],
            f"There is no room for a zoom at {_clock(at)}. Move or remove the other one first.",
        )
    op = {
        "type": "zoom_add",
        "in": block[0],
        "out": block[1],
        "kind": kind,
        "size": ZOOM_SIZES[kind],
    }
    return [_edit(op, f"{NAMES[kind]} at {_clock(at)}")], ""


_JOIN = re.compile(r"\s*(?:,\s*(?:and|then)\b|;|\band then\b|\bthen\b|\band\b|,|\.(?=\s))\s*", re.I)


def split_request(request: str, is_other) -> tuple[str, str]:
    """(the part about zooms, the other commands): "cut the intro and zoom on 'money'".

    is_other(text): True when this part is a clear command of another kind.
    """
    parts = [part for part in _JOIN.split(request) if part.strip()]
    with_zoom = [part for part in parts if _ZOOM.search(part)]
    others = [part for part in parts if not _ZOOM.search(part)]
    if with_zoom and others and all(is_other(part) for part in others):
        return ", ".join(with_zoom), ", ".join(others)
    return request, ""
