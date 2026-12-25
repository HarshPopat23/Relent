import json
import os
import re
import sys
from itertools import chain, zip_longest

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


OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")
OLLAMA_FALLBACK_MODEL = os.getenv("OLLAMA_FALLBACK_MODEL", os.getenv("SARVAM_MODEL", "sarvam-m"))
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")


def get_llm(model: str | None = None, language: str | None = None, **kwargs):
    from core.llm import get_llm as centralized_get_llm

    # temperature=0 for maximum consistency picking IDs; format="json" forces
    # Ollama to constrain output to valid JSON
    return centralized_get_llm(
        model=model or OLLAMA_MODEL,
        fallback_model=OLLAMA_FALLBACK_MODEL,
        language=language,
        temperature=kwargs.get("temperature", 0),
        format=kwargs.get("format", "json"),
        **{k: v for k, v in kwargs.items() if k not in ("temperature", "format")},
    )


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
{{"segment_ids": [7, 2, 8, 3]}}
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


def _trim_to_duration(
    segments_in_relevance_order: list[dict], target_seconds: float | None
) -> list[dict]:
    """Greedily keep adding segments (in the order given) until the total
    duration reaches the target, then stop — this is what actually enforces
    the requested length, since the LLM alone won't reliably self-limit."""
    if target_seconds is None:
        return segments_in_relevance_order

    max_allowed = target_seconds * (1 + DURATION_TOLERANCE)
    total = 0.0
    kept = []

    for seg in segments_in_relevance_order:
        dur = seg["end"] - seg["start"]
        if kept and total + dur > max_allowed:
            continue  # skip this one, but keep looking — a shorter later pick might still fit
        kept.append(seg)
        total += dur
        if total >= target_seconds:
            break

    return kept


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

    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate

    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SELECTOR_SYSTEM_PROMPT),
            (
                "human",
                "User request: {user_request}\n{duration_hint}\n\nTranscript segments:\n{segments}",
            ),
        ]
    )

    chain = prompt | llm | StrOutputParser()

    raw = chain.invoke(
        {
            "user_request": user_request,
            "duration_hint": _duration_hint(target_seconds),
            "segments": _format_segments_for_prompt(segments),
        }
    )

    relevance_ids = _extract_id_list_ordered(raw, max_id=len(segments) - 1)
    return [segments[i] for i in relevance_ids]


def _interleave(ranked_batches: list[list[dict]]) -> list[dict]:
    """Take every batch's best pick, then every second pick, and so on."""
    rounds = chain.from_iterable(zip_longest(*ranked_batches))
    return [segment for segment in rounds if segment is not None]


def select_segments_for_request(segments: list[dict], user_request: str) -> list[dict]:
    """
    Ask the LLM to pick transcript segment IDs (verbatim, in video order) that
    satisfy the user's request (e.g. "script about GSoC, 2 minutes").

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

    # Enforce the requested duration in code, then sort back into video order.
    trimmed = _trim_to_duration(relevance_ordered, target_seconds)
    trimmed.sort(key=lambda seg: seg["start"])

    return trimmed


def build_script_text(selected_segments: list[dict]) -> str:
    """The script is just the verbatim, in-order text of the selected segments —
    every single word necessarily comes from the transcript, because nothing
    here is generated."""
    return " ".join(seg["text"].strip() for seg in selected_segments).strip()
