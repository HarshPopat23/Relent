import json
import re
import sys
from itertools import zip_longest

from core.llm import chat

# Ensure UTF-8 output
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def safe_print(text: str = "") -> None:
    try:
        print(text)
    except Exception:
        try:
            encoding = sys.stdout.encoding or "utf-8"
            print(str(text).encode(encoding, errors="replace").decode(encoding, errors="replace"))
        except Exception:
            pass


SELECTION_SCHEMA = {
    "type": "object",
    "properties": {"segment_ids": {"type": "array", "items": {"type": "integer"}}},
    "required": ["segment_ids"],
    "additionalProperties": False,
}


class ReelSelectionError(Exception):
    """A reel request that cannot be fulfilled, with a message safe to show the user."""


# Commands the reel selector cannot perform. It only picks transcript segments by topic.
_UNSUPPORTED_EDIT = re.compile(
    r"^\s*(?:please\s+)?(?:"
    r"(?:remove|delete|strip|cut\s+out|trim|get\s+rid\s+of)\b.*\b"
    r"(?:silences?|pauses?|dead\s+air|filler(?:\s+words?)?|noise|mistakes?|(?:first|last)\s+\d+)\b"
    r"|(?:cut|trim|clip|keep|remove|delete)\b.*\b\d{1,2}:\d{2}\b"
    r")",
    re.IGNORECASE,
)


def _reject_unsupported_edit(user_request: str) -> None:
    if _UNSUPPORTED_EDIT.search(user_request):
        raise ReelSelectionError(
            "Reel Studio picks moments by topic. It cannot remove silences or filler words, "
            "or cut at exact times yet. Describe a topic instead, for example "
            "'60 second reel about pricing'."
        )


# The LLM never writes new text — it only picks segment IDs. This is what
# guarantees "all words must be from the video": the script text is built
# later by literally joining the chosen segments' original text.
SELECTOR_SYSTEM_PROMPT = """You are selecting exact sentences from a video transcript to build a short reel/script.

You will be given a numbered list of transcript segments. Each line looks like:
[ID] (duration_seconds) text

Rules:
- You must choose ONLY from the given segment IDs. Never invent text.
- Choose segments that are relevant to the user's requested topic.
- Order the IDs by RELEVANCE, most important/on-topic first — NOT by video order (the code will re-sort them into video order afterward, and will cut your list off once it hits the requested duration, so put your best picks first).
- If nothing in the transcript matches the topic, return an empty list.

Respond with ONLY a JSON object of this exact shape, nothing else:
{"segment_ids": [7, 2, 8, 3]}
"""

# How much over the requested duration we allow before we stop adding segments.
DURATION_TOLERANCE = 0.15

# Split the transcript into chunks of at most this many segments per LLM call.
# Smaller/coder models lose instruction-following over long inputs, and a
# 15-20 min video can easily produce 150+ segments in one prompt.
MAX_SEGMENTS_PER_CALL = 60

# A cut must not change what the speaker meant, so a picked line brings the lines it depends on.
MAX_CONTEXT_LINES = 3
MAX_CONTEXT_GAP_SECONDS = 4.0
# Shorter pieces feel choppy, so they also bring the next line.
MIN_PASSAGE_SECONDS = 4.0
# A short line between two kept lines is kept too. It removes a cut.
MAX_BRIDGE_SECONDS = 3.0
_FINISHED = re.compile(r"[.?!][\"'\u2019\u201d)\]]*$")
_NEEDS_LINE_BEFORE = re.compile(
    r"^(?:and|but|so|or|nor|yet|because|since|although|though|unless|until|then|therefore|"
    r"however|instead|otherwise|which|that'?s\s+why|that\s+is\s+why)\b",
    re.IGNORECASE,
)


def _format_segments_for_prompt(segments: list[dict]) -> str:
    lines = []
    for i, seg in enumerate(segments):
        duration = round(seg["end"] - seg["start"], 1)
        lines.append(f"[{i}] ({duration}s) {seg['text']}")
    return "\n".join(lines)


_NUMBER = r"(?<![\w.:])(\d+(?:\.\d+)?)"
_GAP = r"[\s\-\u2010-\u2013]*"
_MINUTES = r"(?:minutes?|mins?)"
_SECONDS = r"(?:seconds?|secs?|s)"
_DURATION = re.compile(
    rf"{_NUMBER}{_GAP}(?:{_MINUTES}|m(?=\s*\d)){_GAP}(?:and\s+)?(\d+(?:\.\d+)?){_GAP}{_SECONDS}\b"
    rf"|{_NUMBER}{_GAP}({_MINUTES}|{_SECONDS})\b"
)
# "the first 30 seconds" is a position in the source, and "the 90s" is a decade.
_NOT_A_LENGTH = re.compile(r"\b(?:first|last|the)\s+$")


def _parse_target_seconds(user_request: str) -> float | None:
    """Read the requested reel length, or None when the request does not state one."""
    text = user_request.lower()
    for match in _DURATION.finditer(text):
        before = _NOT_A_LENGTH.search(text[: match.start()])
        if before and (before.group().strip() != "the" or match.group(4) == "s"):
            continue
        minutes, seconds, value, unit = match.groups()
        if minutes is not None:
            total = float(minutes) * 60 + float(seconds)
        else:
            total = float(value) * (60 if unit.startswith("m") else 1)
        if total > 0:
            return total
    return None


def _duration_hint(target_seconds: float | None) -> str:
    if target_seconds is None:
        return "No specific duration requested — pick a concise set covering the topic."
    return f"Target total duration: approximately {int(target_seconds)} seconds."


def _is_finished(segment: dict) -> bool:
    return bool(_FINISHED.search(segment["text"].strip()))


def _passage(segments: list[dict], index: int, punctuated: bool) -> range:
    """Return the picked line plus the lines it needs to keep its meaning."""

    def close(left: int) -> bool:
        gap = segments[left + 1]["start"] - segments[left]["end"]
        return gap <= MAX_CONTEXT_GAP_SECONDS

    def finished(position: int) -> bool:
        return not punctuated or _is_finished(segments[position])

    first = last = index
    if (
        first > 0
        and close(first - 1)
        and _NEEDS_LINE_BEFORE.search(segments[first]["text"].strip())
    ):
        first -= 1
    # An unfinished line before this one is the start of the same sentence.
    while (
        first > 0
        and index - first < MAX_CONTEXT_LINES
        and not finished(first - 1)
        and close(first - 1)
    ):
        first -= 1
    while (
        last + 1 < len(segments)
        and last - index < MAX_CONTEXT_LINES
        and close(last)
        and (
            not finished(last)
            or segments[last]["end"] - segments[first]["start"] < MIN_PASSAGE_SECONDS
        )
    ):
        last += 1
    return range(first, last + 1)


def _keep_passages(
    segments: list[dict], picks: list[dict], target_seconds: float | None
) -> list[dict]:
    """Add whole passages, best first, until the requested length is reached.

    A passage is added complete or not at all, so the length limit never cuts a sentence.
    """
    position = {id(segment): index for index, segment in enumerate(segments)}
    limit = float("inf") if target_seconds is None else target_seconds * (1 + DURATION_TOLERANCE)
    # Without punctuation, a missing full stop says nothing about where a sentence ends.
    punctuated = sum(map(_is_finished, segments)) >= len(segments) * 0.3
    kept: set[int] = set()
    total = 0.0

    def seconds(indexes) -> float:
        return sum(segments[index]["end"] - segments[index]["start"] for index in indexes)

    for pick in picks:
        new = set(_passage(segments, position[id(pick)], punctuated)) - kept
        length = seconds(new)
        if not new or (kept and total + length > limit):
            continue  # a shorter later passage might still fit
        kept |= new
        total += length
        if target_seconds is not None and total >= target_seconds:
            break

    for index in sorted(kept):
        middle = index + 1
        if middle not in kept and middle + 1 in kept:
            length = seconds([middle])
            if length <= MAX_BRIDGE_SECONDS and total + length <= limit:
                kept.add(middle)
                total += length

    return [segments[index] for index in sorted(kept)]


def _find_int_list_anywhere(parsed) -> list[int] | None:
    """Small/coder models don't always use the exact key name we asked for
    (segment_ids). Instead of failing silently, walk the parsed JSON and use
    the first list made up entirely of ints, wherever it is."""
    if isinstance(parsed, list) and all(isinstance(x, int) for x in parsed):
        return parsed

    if isinstance(parsed, dict):
        # Prefer the exact key first.
        if "segment_ids" in parsed and isinstance(parsed["segment_ids"], list):
            candidate = parsed["segment_ids"]
            if all(isinstance(x, int) for x in candidate):
                return candidate
        # Otherwise take the first list-of-ints value, whatever it's called.
        for value in parsed.values():
            if isinstance(value, list) and value and all(isinstance(x, int) for x in value):
                return value

    return None


def _extract_id_list_ordered(raw: str, max_id: int) -> list[int]:
    """Parse the LLM's JSON output, keeping ID order (relevance order) and
    dropping any invalid/duplicate/out-of-range IDs."""
    ids = None

    try:
        parsed = json.loads(raw)
        ids = _find_int_list_anywhere(parsed)
    except json.JSONDecodeError:
        pass

    if ids is None:
        # Last-resort fallback: pull the first [...] looking array out of the
        # raw text, in case the model wrapped valid JSON in prose despite
        # format="json" (some models still do this).
        match = re.search(r"\[[\s\d,]*\]", raw)
        if match:
            try:
                candidate = json.loads(match.group(0))
                if all(isinstance(x, int) for x in candidate):
                    ids = candidate
            except json.JSONDecodeError:
                pass

    if ids is None:
        safe_print(
            f"⚠️ Reel selector: could not extract any segment IDs. Raw model output was:\n{raw[:500]}"
        )
        raise ReelSelectionError(
            "The AI model returned an unreadable selection. Try again or use a larger model."
        )

    seen = set()
    clean_ids = []
    for i in ids:
        if isinstance(i, int) and 0 <= i <= max_id and i not in seen:
            seen.add(i)
            clean_ids.append(i)

    return clean_ids


def _select_from_batch(
    segments: list[dict], user_request: str, target_seconds: float | None
) -> list[dict]:
    """Run one LLM selection call over a single batch of segments (<= MAX_SEGMENTS_PER_CALL)."""
    if not segments:
        return []

    raw = chat(
        SELECTOR_SYSTEM_PROMPT,
        f"User request: {user_request}\n{_duration_hint(target_seconds)}\n\n"
        f"Transcript segments:\n{_format_segments_for_prompt(segments)}",
        temperature=0,
        json_schema=SELECTION_SCHEMA,
    )
    relevance_ids = _extract_id_list_ordered(raw, max_id=len(segments) - 1)
    return [segments[i] for i in relevance_ids]


def _interleave(ranked_batches: list[list[dict]]) -> list[dict]:
    """Take every batch's best pick, then every second pick, and so on."""
    return [
        segment
        for picks in zip_longest(*ranked_batches)
        for segment in picks
        if segment is not None
    ]


def select_segments_for_request(segments: list[dict], user_request: str) -> list[dict]:
    """
    Ask the LLM to pick transcript segment IDs (verbatim, in video order) that
    satisfy the user's request (e.g. "script about GSoC, 2 minutes").

    Lines that a picked line depends on are added, so a cut does not change its meaning.

    Returns the selected segments UNMODIFIED, in their original video order —
    each still carrying its "start"/"end" timestamps, ready to hand to
    video_clipper.build_reel().

    Long transcripts are split into batches of MAX_SEGMENTS_PER_CALL segments
    each, selected independently, then interleaved and ranked against each
    other — this keeps each prompt small enough for smaller/coder models while
    giving every part of the video a fair chance.
    """
    if not segments:
        return []

    _reject_unsupported_edit(user_request)

    target_seconds = _parse_target_seconds(user_request)

    picks_per_batch = [
        _select_from_batch(
            segments[start : start + MAX_SEGMENTS_PER_CALL], user_request, target_seconds
        )
        for start in range(0, len(segments), MAX_SEGMENTS_PER_CALL)
    ]
    relevance_ordered = _interleave(picks_per_batch)

    # Batches were ranked separately, so compare their best picks against each other.
    if target_seconds is not None and sum(map(bool, picks_per_batch)) > 1:
        finalists = relevance_ordered[:MAX_SEGMENTS_PER_CALL]
        try:
            ranked = _select_from_batch(finalists, user_request, target_seconds)
        except ReelSelectionError:
            ranked = []
        # Unranked finalists follow, so a short answer cannot leave the reel too short.
        relevance_ordered = ranked + [seg for seg in relevance_ordered if seg not in ranked]

    if not relevance_ordered:
        return []

    # Keep whole thoughts and enforce the requested length, in video order.
    return _keep_passages(segments, relevance_ordered, target_seconds)


def build_script_text(selected_segments: list[dict]) -> str:
    """The script is just the verbatim, in-order text of the selected segments —
    every single word necessarily comes from the transcript, because nothing
    here is generated."""
    return " ".join(seg["text"].strip() for seg in selected_segments).strip()
