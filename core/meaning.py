"""Does a cut change what the speaker said? A language model compares both versions.

The rule book is core/meaning_rules.md. This check can miss a problem, so it only warns.
"""

import json
import os
from pathlib import Path

from core.llm import LLMError, Service, chat
from core.review import heard
from core.timeline import EditError, apply_op

RULES = Path(__file__).with_name("meaning_rules.md")
# How many lines around a cut the model sees, and how many lines of the cut on each side.
KEPT_LINES = 8
CUT_LINES = 10
# Every check is one request. More of them take too long.
MAX_CHECKS = 8
REASONS = ["condition", "denial", "question", "joke", "quote", "who", "none"]
SCHEMA = {
    "type": "object",
    "properties": {
        "listener_believes": {"type": "string"},
        "speaker_meant": {"type": "string"},
        "lost_line": {"type": "integer"},
        "rule": {"type": "string", "enum": REASONS},
        "changed": {"type": "boolean"},
    },
    "required": ["listener_believes", "speaker_meant", "lost_line", "rule", "changed"],
    "additionalProperties": False,
}


def service() -> Service | None:
    """The model for this check, or None when the user did not choose one in .env."""
    model = os.getenv("MEANING_MODEL", "").strip()
    if not model:
        return None
    return Service(
        os.getenv("MEANING_BASE_URL", "").strip() or "https://api.groq.com/openai/v1",
        os.getenv("MEANING_API_KEY", "").strip(),
        model,
    )


def places(old: list[int], new: list[int]) -> list[list[tuple[int, bool]]]:
    """One list for each cut: (line, is kept) of the cut and the lines around it.

    -1 stands for lines in the middle of a long cut that are not shown.
    """
    kept, found, position = set(new), [], 0
    while position < len(old):
        if old[position] in kept:
            position += 1
            continue
        first = position
        while position < len(old) and old[position] not in kept:
            position += 1
        before = old[max(0, first - KEPT_LINES) : first]
        after = old[position : position + KEPT_LINES]
        # Stop at another cut. It gets its own check.
        while any(line not in kept for line in before):
            before = before[1:]
        for index, line in enumerate(after):
            if line not in kept:
                after = after[:index]
                break
        cut = old[first:position]
        # Far from a kept line, a cut line cannot be the one that is missing.
        start = cut[:CUT_LINES] if before else []
        end = cut[-CUT_LINES:] if after else []
        shown = cut if len(start) + len(end) >= len(cut) else [*start, -1, *end]
        if before or after:
            found.append(
                [(line, True) for line in before]
                + [(line, False) for line in shown]
                + [(line, True) for line in after]
            )
    return found


def listing(place: list[tuple[int, bool]], lines: list[dict]) -> str:
    return "\n".join(
        "..."
        if line < 0
        else f"{number} {'KEPT' if kept else 'CUT'} {' '.join(lines[line]['text'].split())}"
        for number, (line, kept) in enumerate(place, 1)
    )


def judge(place: list[tuple[int, bool]], lines: list[dict], model: Service | None) -> dict | None:
    """The finding for one cut, or None when the meaning stays. LLMError when there is no answer."""
    raw = chat(
        RULES.read_text(encoding="utf-8"),
        listing(place, lines),
        temperature=0,
        json_schema=SCHEMA,
        local_limit=300,
        service=model,
        effort="medium",
    )
    return read_answer(raw, place)


def read_answer(raw: str, place: list[tuple[int, bool]]) -> dict | None:
    try:
        # Some services put the JSON between other words.
        data = json.loads(raw[raw.index("{") : raw.rindex("}") + 1])
        changed, number, rule = data["changed"], data["lost_line"], data["rule"]
        believes = " ".join(str(data["listener_believes"]).split())
        meant = " ".join(str(data["speaker_meant"]).split())
    except (ValueError, KeyError, TypeError) as exc:
        raise LLMError("The meaning check gave an unreadable answer.") from exc
    if changed is not True or rule not in REASONS or rule == "none":
        return None
    # Without a cut line that proves it, the warning would only be a guess.
    if type(number) is not int or not 1 <= number <= len(place):
        return None
    line, kept = place[number - 1]
    if kept or line < 0:
        return None
    return {"line": line, "rule": rule, "believes": believes[:240], "meant": meant[:240]}


def _repair(change: dict, line: int) -> dict:
    """How far an edge must move to keep this line, for the button. Empty when it cannot help."""
    op = change["op"]
    if op["type"] == "remove":
        first, last = change["removed"][0], change["removed"][-1]
        if first == last or not first <= line <= last:
            return {}
        if line - first <= last - line:
            return {"start": line + 1 - first, "end": 0}
        return {"start": 0, "end": line - 1 - last}
    single = op["type"] == "keep_only" and len(op["parts"]) == 1
    if op["type"] != "keep_part" and not single:
        return {}
    inside = change["kept"]
    if line < inside[0]:
        return {"start": line - inside[0], "end": 0}
    if line > inside[-1]:
        return {"start": 0, "end": line - inside[-1]}
    return {}


def _cuts(timeline: dict, lines: list[dict], proposal: dict):
    """(change, lines before, lines after) for every change that takes something away."""
    changes = proposal["changes"]
    parts = [change for change in changes if change["op"]["type"] == "keep_part"]
    if parts:
        kept = sorted({line for change in parts for line in change["added"]})
        yield None, list(range(len(lines))), kept
        return
    draft = timeline
    for change in changes:
        try:
            changed = apply_op(draft, change["op"])
        except EditError:
            continue
        if change["op"]["type"] in ("remove", "keep_only"):
            yield change, heard(draft, lines), heard(changed, lines)
        if change["accepted"]:
            draft = changed


def check(timeline: dict, lines: list[dict], proposal: dict, model: Service) -> None:
    """Add a "meaning" list to the changes of a proposal. A failure never stops the proposal."""
    done = left_out = 0
    note = ""
    for change, old, new in _cuts(timeline, lines, proposal):
        for place in places(old, new):
            if done >= MAX_CHECKS:
                left_out += 1
                continue
            try:
                found = judge(place, lines, model)
            except LLMError as exc:
                note = f"The meaning check did not finish: {exc}"
                break
            done += 1
            if not found:
                continue
            target, kept = change, new
            if target is None:
                # A clip of several passages: the one that is closest to the missing line.
                target = min(
                    (item for item in proposal["changes"] if item["added"]),
                    key=lambda item: min(abs(line - found["line"]) for line in item["added"]),
                )
                kept = target["added"]
            fix = _repair({**target, "kept": kept}, found["line"])
            target.setdefault("meaning", []).append({**found, **fix})
            # The word check may have found the same sentence. One warning is enough.
            text = lines[found["line"]]["text"].strip()
            target["warnings"] = [item for item in target["warnings"] if text not in item]
        if note:
            break
    if left_out:
        note = note or f"{left_out} more cuts were not checked for their meaning."
    proposal["meaning"] = {"model": model.model, "checked": done, "note": note}
