import json
import re
import sys

from core.llm import chat
from core.passages import choose_passages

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


_LINE_IDS = {"type": "array", "items": {"type": "integer"}}
SELECTION_SCHEMA = {
    "type": "object",
    "properties": {"best": _LINE_IDS, "good": _LINE_IDS},
    "required": ["best", "good"],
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


# The LLM never writes new text and never orders a story. It only marks lines. The script is
# built later by joining the chosen lines, so every word is from the video.
SELECTOR_SYSTEM_PROMPT = """You help cut a short video from a longer one. You mark the transcript lines that matter.

Each line looks like:
[ID] (duration_seconds) text

Read all the lines first. Then mark lines for the user's request:
- "best": lines that directly tell or answer what the user asked for. Mark the whole story or argument, from the line where it begins to the line where it ends, not only its strongest sentence.
- "good": lines that clearly support it, such as a reason, an example or a result.
- Leave out everything else: greetings, other topics, and lines that only share a word with the request.
- Use only the given IDs. Put an ID in one list only.
- If nothing matches the request, return two empty lists.

Respond with ONLY a JSON object of this exact shape, nothing else:
{"best": [4, 5, 6, 7], "good": [12, 13]}
"""

# How much over the requested duration we allow before we stop adding segments.
DURATION_TOLERANCE = 0.15

# Split the transcript into chunks of at most this many segments per LLM call.
# Smaller/coder models lose instruction-following over long inputs, and a
# 15-20 min video can easily produce 150+ segments in one prompt.
MAX_SEGMENTS_PER_CALL = 60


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


def _read_marks(raw: str, max_id: int) -> tuple[list[int], list[int]]:
    """Read the marked line IDs. Small models sometimes return one plain list instead of two."""

    def valid(ids) -> list[int]:
        return [i for i in ids if type(i) is int and 0 <= i <= max_id]

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict) and isinstance(parsed.get("best"), list):
        good = parsed.get("good")
        return valid(parsed["best"]), valid(good if isinstance(good, list) else [])
    return _extract_id_list_ordered(raw, max_id), []


def _mark_batch(
    segments: list[dict], user_request: str, target_seconds: float | None
) -> tuple[list[int], list[int]]:
    """Ask the model to mark the best and good lines of one batch."""
    raw = chat(
        SELECTOR_SYSTEM_PROMPT,
        f"User request: {user_request}\n{_duration_hint(target_seconds)}\n\n"
        f"Transcript segments:\n{_format_segments_for_prompt(segments)}",
        temperature=0,
        json_schema=SELECTION_SCHEMA,
    )
    return _read_marks(raw, max_id=len(segments) - 1)


def select_segments_for_request(segments: list[dict], user_request: str) -> list[dict]:
    """
    Choose the transcript lines for a reel, e.g. for "script about GSoC, 2 minutes".

    The model marks useful lines in batches of MAX_SEGMENTS_PER_CALL. Code then finds the
    whole passages with the most useful speech that fit the requested length.

    Returns the lines UNMODIFIED, in video order, ready for video_clipper.build_reel().
    """
    if not segments:
        return []

    _reject_unsupported_edit(user_request)
    target_seconds = _parse_target_seconds(user_request)

    best: set[int] = set()
    good: set[int] = set()
    for start in range(0, len(segments), MAX_SEGMENTS_PER_CALL):
        batch = segments[start : start + MAX_SEGMENTS_PER_CALL]
        batch_best, batch_good = _mark_batch(batch, user_request, target_seconds)
        best.update(start + i for i in batch_best)
        good.update(start + i for i in batch_good)

    limit = None if target_seconds is None else target_seconds * (1 + DURATION_TOLERANCE)
    return choose_passages(segments, best, good, limit)


def build_script_text(selected_segments: list[dict]) -> str:
    """The script is just the verbatim, in-order text of the selected segments —
    every single word necessarily comes from the transcript, because nothing
    here is generated."""
    return " ".join(seg["text"].strip() for seg in selected_segments).strip()
