"""Relent AI - Turn rated transcript lines into a few whole passages.

A small model can say which lines matter. It is bad at building a story from single
sentences, so this code does that part: it finds the passages with the most useful
speech that fit the requested length, with as few cuts as possible.
"""

import re

from core.video_clipper import MAX_KEPT_PAUSE_SECONDS, PAD_SECONDS

# Worth of one second of speech.
BEST, GOOD, NEXT_TO_BEST, OTHER = 3.0, 1.0, 0.3, -0.6
# A cut must earn its place: four seconds of the best speech pay for one cut.
CUT_COST = 12.0
BROKEN_SENTENCE_COST = 1000.0
# Lines further apart than this do not belong to the same sentence.
MAX_SENTENCE_PAUSE_SECONDS = 4.0
MAX_TIME_STEPS = 400

_FINISHED = re.compile(r"[.?!][\"'\u2019\u201d)\]]*$")
# A passage that opens like this has lost what it refers to.
_LOST_START = re.compile(
    r"^(?:but|because|or|nor|which|then|however|instead|otherwise|although|though|"
    r"that'?s\s+why|that\s+is\s+why|(?:none|some|all|both|each)\s+of\s+(?:this|that|these|those|them))\b",
    re.IGNORECASE,
)
_WEAK_START = re.compile(r"^(?:and|so|this|that|these|those|it|it's|they|he|she)\b", re.IGNORECASE)


def _finished(segment: dict) -> bool:
    return bool(_FINISHED.search(segment["text"].strip()))


def _worth(count: int, best: set[int], good: set[int]) -> list[float]:
    values = []
    for index in range(count):
        if index in best:
            values.append(BEST)
        elif index in good:
            values.append(GOOD)
        elif index - 1 in best or index + 1 in best:
            values.append(NEXT_TO_BEST)
        else:
            values.append(OTHER)
    return values


def choose_passages(
    segments: list[dict], best: set[int], good: set[int], limit_seconds: float | None
) -> list[dict]:
    """Return the lines of the best passages, in video order, within the length limit."""
    if not segments or not (best or good):
        return []
    if limit_seconds is None:
        limit_seconds = segments[-1]["end"] - segments[0]["start"] + len(segments)

    count = len(segments)
    step = max(0.25, limit_seconds / MAX_TIME_STEPS)
    slots = int(limit_seconds / step) + 1
    worth = _worth(count, best, good)
    # Without punctuation, a missing full stop says nothing about where a sentence ends.
    punctuated = sum(map(_finished, segments)) >= count * 0.3
    nothing = float("-inf")

    pauses = [segments[i]["start"] - segments[i - 1]["end"] if i else 1e9 for i in range(count)]
    # True when line i continues the sentence of line i - 1.
    continues = [
        bool(i)
        and punctuated
        and not _finished(segments[i - 1])
        and pauses[i] <= MAX_SENTENCE_PAUSE_SECONDS
        for i in range(count)
    ]

    # skipped[t] and kept[t]: the best total so far, using t steps, without or with the last line.
    skipped = [0.0] + [nothing] * (slots - 1)
    kept = [nothing] * slots
    history = []
    spoken = 0.0
    for i, segment in enumerate(segments):
        speech = segment["end"] - segment["start"]
        value = worth[i] * speech
        pause = pauses[i] if pauses[i] <= MAX_KEPT_PAUSE_SECONDS else 2 * PAD_SECONDS
        # Round the running time, not each line, so small errors cannot add up.
        before, spoken = spoken, spoken + speech + pause
        extend_by = round(spoken / step) - round(before / step)
        start_by = max(1, round((speech + 2 * PAD_SECONDS) / step))
        start_cost = CUT_COST
        text = segment["text"].strip()
        if continues[i]:
            start_cost += BROKEN_SENTENCE_COST
        elif i and _LOST_START.search(text):
            start_cost += CUT_COST
        elif i and _WEAK_START.search(text):
            start_cost += CUT_COST / 3
        stop_cost = BROKEN_SENTENCE_COST if continues[i] else 0.0

        new_skipped, new_kept, skip_from, keep_from = [], [], [], []
        for t in range(slots):
            stopped = kept[t] - stop_cost
            new_skipped.append(max(skipped[t], stopped))
            skip_from.append(stopped > skipped[t])
            extended = kept[t - extend_by] if t >= extend_by else nothing
            started = skipped[t - start_by] - start_cost if t >= start_by else nothing
            new_kept.append(max(extended, started) + value)
            keep_from.append(extended >= started)
        history.append((skip_from, keep_from, extend_by, start_by))
        skipped, kept = new_skipped, new_kept

    total, t, is_kept = max(
        max((value, -t, False) for t, value in enumerate(skipped)),
        max((value, -t, True) for t, value in enumerate(kept)),
    )
    t = -t
    chosen = []
    for i in range(count - 1, -1, -1):
        skip_from, keep_from, extend_by, start_by = history[i]
        if is_kept:
            chosen.append(i)
            is_kept = keep_from[t]
            t -= extend_by if is_kept else start_by
        else:
            is_kept = skip_from[t]
    if not chosen:
        # Nothing was worth a cut, so return the best single line with the rest of its sentence.
        first = last = min(best or good)
        while continues[first]:
            first -= 1
        while last + 1 < count and continues[last + 1]:
            last += 1
        chosen = range(first, last + 1)
    return [segments[i] for i in sorted(chosen)]
