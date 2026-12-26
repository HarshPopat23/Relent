"""Suggested edits wait here until the user accepts them. The AI never changes the edit itself."""

import re
from uuid import uuid4

from core.passages import _LEADS_ON, _LOST_START
from core.timeline import EditError, apply_op, frame, total_frames

# Leaving out a line with one of these words can turn the meaning around.
_TURNS_MEANING = re.compile(
    r"\b(?:not|never|no|but|unless|except|only|if|however|although|without|\w+n[\u2019']t)\b", re.I
)
PAD_SECONDS = 0.15


def line_range(timeline: dict, lines: list[dict], first: int, last: int) -> dict:
    """Source frames of whole transcript lines, counted from 0, with a little room around them."""
    if not 0 <= first <= last < len(lines):
        raise EditError("There is no such line in the transcript.")
    start, end = lines[first]["start"] - PAD_SECONDS, lines[last]["end"] + PAD_SECONDS
    if first:
        start = max(start, (lines[first - 1]["end"] + lines[first]["start"]) / 2)
    if last + 1 < len(lines):
        end = min(end, (lines[last]["end"] + lines[last + 1]["start"]) / 2)
    low, high = frame(timeline, start), frame(timeline, end)
    if low >= high:
        raise EditError("That line is too short to edit.")
    return {"in": low, "out": high}


def heard(timeline: dict, lines: list[dict]) -> list[int]:
    """The lines that are mostly heard in the edit, in the order of the edit."""
    found = []
    for clip in timeline["clips"]:
        for number, line in enumerate(lines):
            start, end = frame(timeline, line["start"]), frame(timeline, line["end"])
            overlap = min(end, clip["out"]) - max(start, clip["in"])
            if overlap > 0 and overlap >= (end - start) / 2:
                found.append(number)
    return found


def warnings(
    before: list[int], after: list[int], lines: list[dict], also_kept: set[int] | None = None
) -> list[str]:
    """Places to listen to. These are simple word checks. They cannot prove a cut is safe.

    also_kept: lines that other parts of the same clip keep.
    """
    found = []
    joins = [(None, after[0])] if after else []
    joins += [(a, b) for a, b in zip(after, after[1:], strict=False) if b != a + 1]
    old = {(None, before[0])} if before else set()
    old |= set(zip(before, before[1:], strict=False))
    kept = set(after) | (also_kept or set())
    for left, right in joins:
        if (left, right) in old:
            continue
        if right and right - 1 not in kept and _LOST_START.search(lines[right]["text"].strip()):
            found.append(f"Starts in the middle of a thought: “{lines[right]['text'].strip()}”")
        if left is None:
            continue
        if _LEADS_ON.search(lines[left]["text"].strip()):
            found.append(f"Stops before the point is made: “{lines[left]['text'].strip()}”")
        dropped = left + 1
        if dropped < len(lines) and dropped not in kept:
            text = lines[dropped]["text"].strip()
            if _TURNS_MEANING.search(text):
                found.append(f"The next sentence may change the meaning: “{text}”")
    if (
        after
        and after[-1] + 1 < len(lines)
        and after[-1] + 1 not in kept
        and after[-1] != (before[-1] if before else None)
    ):
        text = lines[after[-1] + 1]["text"].strip()
        if _TURNS_MEANING.search(text):
            found.append(f"The next sentence may change the meaning: “{text}”")
    return found


def make_proposal(
    timeline: dict, revision: int, lines: list[dict], edits: list[dict], title: str, reply: str = ""
) -> dict:
    """edits: [{"op": {...}, "label": "...", "reason": "..."}]. Edits that cannot work are listed.

    An edit with "sure": False is shown, but it is not chosen until the user keeps it.
    """
    changes, problems, draft = [], [], timeline
    for edit in edits:
        try:
            changed = apply_op(draft, edit["op"])
        except EditError as exc:
            problems.append(f"{edit['label']}: {exc}")
            continue
        if changed["clips"] == draft["clips"] and all(
            changed.get(key) == draft.get(key) for key in ("captions", "shape", "crop_x")
        ):
            continue
        old, new = heard(draft, lines), heard(changed, lines)
        if old and not new:
            # A few silent seconds at the end are not an edit that anyone asked for.
            problems.append(f"{edit['label']}: This would leave no speech in the edit.")
            continue
        changes.append(
            {
                "id": len(changes) + 1,
                "op": edit["op"],
                "label": edit["label"],
                "reason": edit.get("reason", ""),
                "removed": sorted(set(old) - set(new)),
                "added": sorted(set(new) - set(old)),
                "warnings": warnings(old, new, lines),
                "accepted": edit.get("sure", True),
            }
        )
        if edit.get("sure", True):
            draft = changed
    return {
        "id": uuid4().hex,
        "title": title,
        "reply": reply,
        "revision": revision,
        "changes": changes,
        "problems": problems,
        "frames_before": total_frames(timeline),
        "frames_after": total_frames(draft),
    }


def make_clip_proposal(
    timeline: dict,
    revision: int,
    lines: list[dict],
    parts: list[tuple[float, float]],
    title: str,
    reasons: list[str] | None = None,
) -> dict:
    """Review a clip that the AI chose, one passage at a time. parts: seconds in the source."""
    changes = []
    ranges = [{"in": frame(timeline, start), "out": frame(timeline, end)} for start, end in parts]
    spoken = [heard({**timeline, "clips": [{"id": 0, **part}]}, lines) for part in ranges]
    all_kept = {line for words in spoken for line in words}
    for number, (part, words) in enumerate(zip(ranges, spoken, strict=True)):
        changes.append(
            {
                "id": number + 1,
                "op": {"type": "keep_part", **part},
                "label": f"Keep passage {number + 1}",
                "reason": reasons[number] if reasons else "",
                "removed": [],
                "added": words,
                "warnings": warnings([], words, lines, all_kept),
                "accepted": True,
            }
        )
    proposal = {
        "id": uuid4().hex,
        "title": title,
        "reply": "",
        "revision": revision,
        "changes": changes,
        "problems": [],
        "frames_before": total_frames(timeline),
    }
    proposal["frames_after"] = total_frames(apply_accepted(timeline, proposal)[0])
    return proposal


def move_edges(
    timeline: dict, lines: list[dict], proposal: dict, change_id: int, start: int, end: int
) -> None:
    """Move the first and last line of one suggestion. start and end: lines to add, or below zero.

    Only the user knows exactly where a story begins and ends, so this must be easy to correct.
    """
    change = next((c for c in proposal["changes"] if c["id"] == change_id), None)
    if change is None:
        raise EditError("There is no such change.")
    op = change["op"]
    single = op["type"] == "keep_only" and len(op["parts"]) == 1
    if not single and op["type"] not in ("remove", "add", "keep_part"):
        raise EditError("This change has no start and end.")
    part = op["parts"][0] if single else op
    inside = heard({**timeline, "clips": [{"id": 0, "in": part["in"], "out": part["out"]}]}, lines)
    if not inside:
        raise EditError("There is no speech in this part.")
    first, last = inside[0] + start, inside[-1] + end
    if not 0 <= first <= last < len(lines):
        raise EditError("This part cannot get longer or shorter there.")
    bounds = line_range(timeline, lines, first, last)
    new = {**op, "parts": [bounds]} if single else {**op, **bounds}
    if op["type"] == "keep_part":
        words = list(range(first, last + 1))
        others = {n for c in proposal["changes"] if c is not change for n in c["added"]}
        details = {"added": words, "warnings": warnings([], words, lines, others | set(words))}
    else:
        changed = apply_op(timeline, new)
        old, now = heard(timeline, lines), heard(changed, lines)
        if old and not now:
            raise EditError("This would leave no speech in the edit.")
        details = {
            "removed": sorted(set(old) - set(now)),
            "added": sorted(set(now) - set(old)),
            "warnings": warnings(old, now, lines),
        }
    names = f"line {first + 1}" if first == last else f"lines {first + 1} to {last + 1}"
    label = re.sub(r"\blines? \d+(?: to \d+)?", names, change["label"])
    change.update(details, op=new, label=label)


def apply_accepted(timeline: dict, proposal: dict) -> tuple[dict, list[str]]:
    """Apply the accepted changes to the timeline. Returns it with any change that no longer fits."""
    failed = []
    accepted = [change for change in proposal["changes"] if change["accepted"]]
    parts = [change["op"] for change in accepted if change["op"]["type"] == "keep_part"]
    if parts:
        timeline = apply_op(timeline, {"type": "keep_only", "parts": parts})
    for change in accepted:
        if change["op"]["type"] == "keep_part":
            continue
        try:
            timeline = apply_op(timeline, change["op"])
        except EditError as exc:
            failed.append(f"{change['label']}: {exc}")
    return timeline, failed
