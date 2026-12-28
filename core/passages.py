"""Relent AI - Turn rated transcript lines into a few whole passages.

A small model can say which lines matter. It is bad at building a story from single
sentences, so this code does that part: it finds the passages with the most useful
speech that fit the requested length, with as few cuts as possible.
"""

import re

from core.video_clipper import MAX_KEPT_PAUSE_SECONDS, PAD_SECONDS, reel_seconds

# Worth of one second of speech.
BEST, GOOD, NEXT_TO_BEST, OTHER = 3.0, 1.0, 0.3, -0.6
# The passage that the model ranked first. It should be in the reel even when it needs a cut.
TOP_SCORE = 14
# A cut must earn its place: four seconds of the best speech pay for one cut.
CUT_COST = 12.0
BROKEN_SENTENCE_COST = 1000.0
# Speech past the requested length must be clearly good to be worth it.
EXTRA_SECOND_COST = 2.0
# Lines further apart than this do not belong to the same sentence.
MAX_SENTENCE_PAUSE_SECONDS = 4.0
MAX_TIME_STEPS = 400
# One piece of the video cannot join two thoughts that do not belong together. So one piece is
# taken when it is worth at least this share of the best choice with cuts, and is long enough.
ONE_PIECE_SHARE = 0.7
ONE_PIECE_LENGTH = 0.7

_FINISHED = re.compile(r"[.?!][\"'\u2019\u201d)\]]*$")
# A passage that opens like this has lost what it refers to.
_LOST_START = re.compile(
    r"^(?:but|because|or|nor|which|then|however|instead|otherwise|although|though|"
    r"that'?s\s+why|that\s+is\s+why|(?:none|some|all|both|each)\s+of\s+(?:this|that|these|those|them))\b",
    re.IGNORECASE,
)
# A passage must not stop on a line that only announces the next one.
_LEADS_ON = re.compile(
    r"(?::|\b(?:(?:want|like)\s+to\s+ask(?:\s+(?:all|each|every\s+one)\s+of)?(?:\s+you)?|"
    r"let\s+me\s+(?:tell|show|explain|ask)(?:\s+(?:to\s+)?you)?|for\s+example|as\s+follows|"
    r"(?:here(?:'s|\s+is)|this\s+is)\s+(?:why|how|what)))\W*$",
    re.IGNORECASE,
)
_WEAK_START = re.compile(r"^(?:and|so|this|that|these|those|it|it's|they|he|she)\b", re.IGNORECASE)


def sentence_end(text: str) -> bool:
    return bool(_FINISHED.search(text.strip()))


def _finished(segment: dict) -> bool:
    return sentence_end(segment["text"])


def split_passages(segments: list[dict]) -> list[range]:
    """Split the transcript into parts of about 15 to 45 seconds that end with a sentence."""
    parts = []
    first = 0
    for i, segment in enumerate(segments):
        if i + 1 == len(segments):
            parts.append(range(first, i + 1))
            break
        length = segment["end"] - segments[first]["start"]
        after = segments[i + 1]
        pause = after["start"] - segment["end"]
        good_place = _finished(segment) and not _LOST_START.search(after["text"].strip())
        if (
            (good_place and length >= 15 and pause >= 1.2)
            or (good_place and length >= 30)
            or (_finished(segment) and length >= 45)
            or length >= 60
        ):
            parts.append(range(first, i + 1))
            first = i + 1
    return parts


def worth_from_marks(count: int, best: set[int], good: set[int]) -> list[float]:
    """Worth of each line when the model only marked lines."""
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


def worth_from_scores(
    count: int, parts: list[range], scores: dict[int, int], best: set[int], good: set[int]
) -> list[float]:
    """Worth of each line from its passage's score (0 to 10, or TOP_SCORE),
    adjusted by the marked lines."""
    # Some models never give a high score, so the best passages always count as at least 8.
    top = max(scores.values())
    lift = max(0, 8 - top)
    values = [-1.0] * count
    marked_parts = {n for n, part in enumerate(parts) if any(i in best or i in good for i in part)}
    for number, part in enumerate(parts):
        score = scores.get(number, 0)
        ceiling = (TOP_SCORE - 4) / 2 if score == TOP_SCORE else BEST
        base = max(-1.0, min(ceiling, (score + (lift if score >= top - 1 else 0) - 4) / 2))
        for i in part:
            values[i] = base
            if number in marked_parts and base > 0:
                if i in best:
                    values[i] = min(ceiling, max(base + 0.5, 1.5))
                elif i not in good:
                    values[i] = base - 0.5
    return values


def choose_passages(
    segments: list[dict],
    worth: list[float],
    limit_seconds: float | None = None,
    target_seconds: float | None = None,
) -> list[dict]:
    """Return the lines of the best passages, in video order, within the length limit.

    worth is the value of one second of each line. Below zero means it does not help.
    When the reel is far too short, more cuts are allowed, but never lines that do not help.
    """
    picked: list[dict] = []
    for cut_cost in (CUT_COST, CUT_COST / 2, CUT_COST / 4):
        picked = _best_passages(segments, worth, limit_seconds, target_seconds, cut_cost)
        if target_seconds is None or reel_seconds(picked) >= target_seconds * 0.75:
            break
    return _one_piece(segments, worth, limit_seconds, target_seconds, picked) or picked


def _one_piece(
    segments: list[dict],
    worth: list[float],
    limit_seconds: float | None,
    target_seconds: float | None,
    picked: list[dict],
) -> list[dict]:
    """One piece without a cut that is almost as good as the picked passages, or []."""
    where = {id(line): number for number, line in enumerate(segments)}
    chosen = [where[id(line)] for line in picked]
    joins = sum(b != a + 1 for a, b in zip(chosen, chosen[1:], strict=False))
    if not joins or limit_seconds is None or target_seconds is None:
        return []
    punctuated = sum(map(_finished, segments)) >= len(segments) * 0.3
    # The line that is worth most must stay in.
    needed = max(chosen, key=lambda number: worth[number])

    def value(first: int, last: int) -> float:
        lines = range(first, last + 1)
        return sum(worth[n] * (segments[n]["end"] - segments[n]["start"]) for n in lines)

    def whole(first: int, last: int) -> bool:
        """It starts and ends with a sentence, and does not open in the middle of a thought."""
        starts = first == 0 or (
            (not punctuated or _finished(segments[first - 1]))
            and not _LOST_START.search(segments[first]["text"].strip())
        )
        return starts and (not punctuated or _finished(segments[last]))

    best, best_value = [], 0.0
    enough = ONE_PIECE_SHARE * sum(
        worth[n] * (segments[n]["end"] - segments[n]["start"]) for n in chosen
    )
    for first in range(needed, -1, -1):
        if segments[needed]["end"] - segments[first]["start"] > limit_seconds:
            break
        for last in range(needed, len(segments)):
            length = segments[last]["end"] - segments[first]["start"]
            if length > limit_seconds:
                break
            if length < target_seconds * ONE_PIECE_LENGTH or not whole(first, last):
                continue
            found = value(first, last)
            if found >= enough and found > best_value:
                best, best_value = segments[first : last + 1], found
    return best


def _best_passages(
    segments: list[dict],
    worth: list[float],
    limit_seconds: float | None,
    target_seconds: float | None,
    cut_cost: float,
) -> list[dict]:
    if not segments or max(worth) <= 0:
        return []
    if limit_seconds is None:
        limit_seconds = segments[-1]["end"] - segments[0]["start"] + len(segments)

    count = len(segments)
    step = max(0.25, limit_seconds / MAX_TIME_STEPS)
    slots = int(limit_seconds / step) + 1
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
        start_cost = cut_cost
        text = segment["text"].strip()
        if continues[i]:
            start_cost += BROKEN_SENTENCE_COST
        elif i and _LOST_START.search(text):
            start_cost += cut_cost
        elif i and _WEAK_START.search(text):
            start_cost += cut_cost / 3
        stop_cost = 0.0
        if continues[i]:
            stop_cost = BROKEN_SENTENCE_COST
        elif i and _LEADS_ON.search(segments[i - 1]["text"].strip()):
            stop_cost = cut_cost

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

    def final(value: float, t: int) -> float:
        extra = 0.0 if target_seconds is None else max(0.0, t * step - target_seconds)
        return value - extra * EXTRA_SECOND_COST

    last_stop_cost = cut_cost if _LEADS_ON.search(segments[-1]["text"].strip()) else 0.0
    _, t, is_kept = max(
        max((final(value, t), -t, False) for t, value in enumerate(skipped)),
        max((final(value - last_stop_cost, t), -t, True) for t, value in enumerate(kept)),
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
        first = last = max(range(count), key=lambda i: worth[i])
        while continues[first]:
            first -= 1
        while last + 1 < count and continues[last + 1]:
            last += 1
        chosen = range(first, last + 1)
    return [segments[i] for i in sorted(chosen)]
