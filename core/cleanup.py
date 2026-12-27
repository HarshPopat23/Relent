"""Find pauses and filler words such as "um". No AI model is needed for this.

A pause is found in the sound itself, so music and laughter between two sentences stay.
"""

import re
from fractions import Fraction

import numpy

from core.timeline import MIN_CLIP_SECONDS, word_moment

SOUND_RATE = 16000
WINDOW_SECONDS = 0.02
# Shorter pauses belong to normal speech. A little of every pause stays, or it sounds rushed.
MIN_PAUSE_SECONDS = 0.7
KEPT_SECONDS = 0.15
# A pause is this much quieter than the speech (in decibels), or nearly as quiet as the room.
QUIETER = 30
ROOM = 6
AT_LEAST_QUIETER = 18

FILLERS = {"um", "umm", "uhm", "uh", "uhh", "erm"}
_ONLY_LETTERS = re.compile(r"[^a-z]")
_PAUSES = r"silences?|silent|pauses?|dead\s+air|gaps?|quiet"
_FILLERS = r"fillers?|u+m+s?|u+h+s?|uhms?|erms?"
_NOUN = re.compile(rf"\b(?:{_PAUSES}|{_FILLERS})\b", re.IGNORECASE)
# The request must have no other word. "Cut the part about silence" is about a topic.
_ALLOWED = re.compile(
    rf"\b(?:{_PAUSES}|{_FILLERS}|please|can|could|you|just|now|also|cut|remove|delete|trim|take|get|"
    r"rid|of|out|all|the|every|any|each|long|awkward|empty|unnecessary|boring|words?|sounds?|parts?|"
    r"moments?|bits?|sections?|and|or|like|from|in|this|my|whole|entire|video|clip|edit|clean|up|"
    r"tighten|shorten|it)\b",
    re.IGNORECASE,
)
_VERB = re.compile(r"\b(?:cut|remove|delete|trim|take|rid|clean|tighten|shorten)\b", re.IGNORECASE)


def wanted(request: str) -> set[str]:
    """{"pauses", "fillers"} for a request such as "remove the pauses and ums"."""
    if not _VERB.search(request) or not _NOUN.search(request):
        return set()
    if re.search(r"\w", _ALLOWED.sub(" ", request)):
        return set()
    kinds = {"pauses": _PAUSES, "fillers": _FILLERS}
    return {kind for kind, words in kinds.items() if re.search(rf"\b(?:{words})\b", request, re.I)}


def _all_words(lines: list[dict]) -> list[tuple[float, float, str]]:
    """Every word with its time. A line without word times counts as one long word."""
    return [
        (float(start), float(end), text)
        for line in lines
        for start, end, text in line.get("words") or [(line["start"], line["end"], line["text"])]
    ]


def _is_filler(text: str) -> bool:
    words = [_ONLY_LETTERS.sub("", word) for word in text.lower().split()]
    return bool(words) and all(word in FILLERS for word in words)


def find_fillers(lines: list[dict]) -> list[tuple[float, float]]:
    """Source seconds of every filler word."""
    words, found = _all_words(lines), []
    for number, (start, end, text) in enumerate(words):
        if not _is_filler(text):
            continue
        before = words[number - 1][1] if number else 0.0
        after = words[number + 1][0] if number + 1 < len(words) else end + 1
        # The end of a word is not exact. Up to the next word there is nothing else to hear.
        found.append((max(before, start - 0.04), min(after, max(end, start + 0.1) + 0.25)))
    return found


def _loudness(samples: numpy.ndarray) -> numpy.ndarray:
    """Decibels for each window. In parts, because a long video has a lot of sound."""
    size, minute = round(WINDOW_SECONDS * SOUND_RATE), 60 * SOUND_RATE
    parts = []
    for first in range(0, len(samples), minute):
        part = samples[first : first + minute]
        part = part[: len(part) // size * size].reshape(-1, size).astype(numpy.float32)
        parts.append(numpy.sqrt((part**2).mean(axis=1)))
    power = numpy.concatenate(parts) if parts else numpy.zeros(0)
    return 20 * numpy.log10(numpy.maximum(power, 1.0))


def find_pauses(samples: numpy.ndarray, lines: list[dict]) -> list[tuple[float, float]]:
    """Source seconds of every pause, without the short rest that stays on both sides."""
    loud = _loudness(samples)
    words = _all_words(lines)
    spoken = numpy.zeros(len(loud), bool)
    exact = any(line.get("words") for line in lines)
    for start, end, text in words:
        if exact:
            # The full stop after a word can have a late time, far inside the pause.
            end = min(end, start + 0.2 + 0.05 * len(text))
        spoken[int(start / WINDOW_SECONDS) : int(end / WINDOW_SECONDS) + 1] = True
    if not spoken.any():
        return []
    speech = float(numpy.median(loud[spoken]))
    room = float(numpy.percentile(loud, 5))
    limit = min(max(room + ROOM, speech - QUIETER), speech - AT_LEAST_QUIETER)
    quiet = loud < limit
    # Words with exact times are never a pause, also when they are whispered.
    if exact:
        quiet &= ~spoken
    # One click or breath does not end a pause.
    edges = numpy.flatnonzero(numpy.diff(numpy.r_[False, quiet, False].astype(int)))
    runs: list[list[int]] = []
    for first, last in edges.reshape(-1, 2).tolist():
        if runs and first - runs[-1][1] <= 2 and not spoken[runs[-1][1] : first].any():
            runs[-1][1] = last
        else:
            runs.append([first, last])
    found = []
    for first, last in runs:
        start, end = first * WINDOW_SECONDS, last * WINDOW_SECONDS
        if end - start >= MIN_PAUSE_SECONDS:
            found.append((start + KEPT_SECONDS, end - KEPT_SECONDS))
    return found


def _fitting(
    timeline: dict, cuts: list[tuple[int, int, str]], words: list[tuple[float, float, str]]
) -> list[tuple[int, int, str]]:
    """Cuts inside the pieces of the edit that leave no speech in a rest that is too short to keep."""
    rate = Fraction(timeline["rate"])
    shortest = max(1, round(MIN_CLIP_SECONDS * rate))
    middles = sorted(float(word_moment(start, end) * rate) for start, end, _ in words)
    fillers = {
        float(word_moment(start, end) * rate) for start, end, text in words if _is_filler(text)
    }

    def loses_speech(first: int, last: int) -> bool:
        return 0 < last - first < shortest and any(
            first <= middle <= last and middle not in fillers for middle in middles
        )

    kept: list[tuple[int, int, str]] = []
    for clip in timeline["clips"]:
        mine: list[tuple[int, int, str]] = []
        # The longest first, so one "um" never stops the cut of a long pause next to it.
        for first, last, kind in sorted(cuts, key=lambda cut: cut[0] - cut[1]):
            before = max((cut[1] for cut in mine if cut[0] <= first), default=clip["in"])
            after = min((cut[0] for cut in mine if cut[0] > first), default=clip["out"])
            first, last = max(first, before), min(last, after)
            if last - first < 2 or loses_speech(before, first) or loses_speech(last, after):
                continue
            mine.append((first, last, kind))
        kept += sorted(mine)
    return kept


def _length(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f} seconds"
    return f"{int(seconds // 60)} min {int(seconds % 60)} s"


def plan(
    kinds: set[str], timeline: dict, lines: list[dict], samples: numpy.ndarray
) -> tuple[list[dict], str]:
    """Edits for make_proposal, and a reply. One edit for all pauses and one for all fillers."""
    rate = Fraction(timeline["rate"])
    found = [("pauses", part) for part in find_pauses(samples, lines)] if "pauses" in kinds else []
    if "fillers" in kinds:
        found += [("fillers", part) for part in find_fillers(lines)]
    cuts = [(-int(-start * rate // 1), int(end * rate // 1), kind) for kind, (start, end) in found]
    fitting = _fitting(timeline, cuts, _all_words(lines))
    edits = []
    for kind, one, many, reason in (
        ("pauses", "pause", "pauses", "Nobody speaks there, and it is quiet."),
        ("fillers", "filler word", "filler words", "Only “um”, “uh” and similar sounds."),
    ):
        parts = [{"in": first, "out": last} for first, last, name in fitting if name == kind]
        if parts:
            length = _length(float(sum(part["out"] - part["in"] for part in parts) / rate))
            count = f"1 {one}" if len(parts) == 1 else f"{len(parts)} {many}"
            edits.append(
                {
                    "op": {"type": "remove_parts", "parts": parts},
                    "label": f"Cut {count}, {length}",
                    "reason": reason,
                }
            )
    notes = []
    if not edits:
        names = " or ".join(
            {"pauses": "long pauses", "fillers": "filler words"}[k]
            for k in sorted(kinds, reverse=True)
        )
        notes.append(f"I found no {names} in this edit.")
    if "fillers" in kinds and not any(line.get("words") for line in lines):
        notes.append(
            "This project has no word times yet, so I can only find an “um” that stands alone. "
            "Add the video again as a new project to find more of them."
        )
    return edits, " ".join(notes)
