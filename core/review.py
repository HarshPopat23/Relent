"""Suggested edits wait here until the user accepts them. The AI never changes the edit itself."""

import re
from uuid import uuid4

from core.passages import _FINISHED, _LEADS_ON, _LOST_START
from core.timeline import EditError, apply_op, frame, spoken_lines, total_frames
from core.video_clipper import kept_ranges

# A cut sentence that limits, corrects or takes back what was said just before it.
LIMITS = re.compile(
    r"^(?:well,?\s+|and\s+|so\s+)?(?:but\s+(?:[\w\u2019']+\s+){0,2}(?:only|not|never|if|when|unless|sometimes|"
    r"\w+n[\u2019']t|that[\u2019']?s|it[\u2019']?s|that|it)\b|(?:only\s+)?(?:if|when)\s.*,\s*(?:i\s+mean|of\s+course)\W*$|"
    r"only\s+(?:if|when|for)\b|unless\b|except\b|although\b|however\b|"
    r"as\s+long\s+as\b|provided\b|if\s+(?:he|she|they|it|you|we)\s.*\bfirst\W*$|"
    r"(?:it|that|this)\s+only\b)",
    re.IGNORECASE,
)
# "I'm not saying it is always bad": this limits a claim wherever the sentence starts.
NOT_SAYING = re.compile(
    r"\bi(?:[\u2019']m|\s+am)\s+not\s+(?:saying|suggesting)\b|\b(?:do\s+not|don[\u2019']t)\s+get\s+me\s+wrong\b|"
    r"\b(?:that|this|it)\s+does(?:n[\u2019']t|\s+not)\s+mean\b",
    re.IGNORECASE,
)
# Any word that can limit a claim. Much too wide for a warning, but enough to ask a model.
CUES = re.compile(
    r"\b(?:but|if|unless|except|only|not|never|no|sometimes|always|although|however|actually|"
    r"wrong|true|\w+n[\u2019']t)\b",
    re.IGNORECASE,
)
TAKES_BACK = re.compile(
    r"\b(?:kidding|joking|(?:a|the)\s+joke|sarcas\w+|never\s+happened|correct\s+(?:that|this|myself)|"
    r"(?:that|this|it)(?:\s+(?:is|was)|[\u2019']s)\s+(?:not\s+(?:true|right|what)|wrong|false|a\s+lie|"
    r"exactly\s+what\s+you\s+should)|"
    r"(?:is|was)n[\u2019']t\s+(?:true|right)|(?:i|we)\s+(?:was|were)\s+(?:completely\s+|totally\s+)?wrong|"
    r"sorry,?\s+(?:not|no|i\s+mean)|no,?\s+seriously|(?:do\s+not|don[\u2019']t)\s+do\s+(?:this|that))\b",
    re.IGNORECASE,
)
# "Never." means nothing without the question before it.
SHORT_ANSWER = re.compile(
    r"^(?:yes|yeah|yep|no|nope|never|not|absolutely|definitely|of\s+course|exactly|sure|maybe|"
    r"probably|certainly)\b",
    re.IGNORECASE,
)
ANSWER_WORDS = 7
# "My father always told me." The next sentence is not the opinion of the speaker.
OTHER_VOICE = re.compile(
    r"^(?!.*\bI(?:[\u2019']m)?\s+(?:(?:always|also|often|usually|just|sometimes|never)\s+)?(?:say|said|saying|tell|told|telling|think|wrote)\b)(?!.*\b(?:think|tell|talk)s?\s+(?:about|of)\b).*\b(?:says?|said|saying|tells?|told|telling|"
    r"claims?|claimed|thinks?|wrote|his\s+words|her\s+words|their\s+words)"
    r"(?:\s+(?!not\b)[\w\u2019']+){0,4}\s*[.:,]?$",
    re.IGNORECASE,
)
# The sentence "if I can be smart about it" waits for "I'll make the difference".
OPEN_CONDITION = re.compile(
    r"\b(?:if|when|whenever|unless|once|as\s+long\s+as|until)\s+(?:[^\s,]+\s+){1,24}[^\s,]+\W*$",
    re.IGNORECASE,
)
RESULT = re.compile(
    r"^(?:then\s+)?(?:i|you|we|they|he|she|it|that)(?:[\u2019']ll|[\u2019']d|\s+will|\s+would|"
    r"\s+can|\s+won[\u2019']t|\s+should)\b",
    re.IGNORECASE,
)
# "And this is, I'm not saying all the time" goes on with the sentence that was cut before it.
_GOES_ON = re.compile(
    r"^(?:and|but|so|or|because|also|plus)\b[\s,]+(?:(?:again|i\s+mean|you\s+know|listen|like|then)[\s,]+)*"
    r"(?:this|that|these|those|it|they|them|he|she|which|only|not|if|when|unless|even|sometimes|"
    r"i(?:[\u2019']m|\s+am)\s+not\s+saying)\b",
    re.IGNORECASE,
)
_NEEDS_BEFORE = re.compile(
    r"^(?:because|which|otherwise|that'?s\s+why|that\s+is\s+why|"
    r"(?:none|some|all|both|each)\s+of\s+(?:this|that|these|those|them))\b",
    re.IGNORECASE,
)
# "Right?" and "Okay?" are not real questions.
QUESTION_WORDS = 3
# How far behind the end of a kept part a correction can be.
CORRECTION_LINES = 3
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


def is_question(text: str) -> bool:
    """A question that needs an answer. "It is easy, right?" and "You know what?" do not."""
    text = text.strip()
    if re.fullmatch(r"(?:(?:and|but|so|oh|well),?\s+)*(?:you\s+know|guess)\s+what\?", text, re.I):
        return False
    tag = re.search(r"[\s,](?:right|okay|ok|you\s+know|yeah|huh)\?$", text, re.IGNORECASE)
    return text.endswith("?") and not tag and len(text.split()) >= QUESTION_WORDS


def heard(timeline: dict, lines: list[dict]) -> list[int]:
    """The lines that are mostly heard in the edit, in the order of the edit."""
    return [entry["line"] for entry in spoken_lines(timeline, lines)]


def _sentence(lines: list[dict], last: int) -> str:
    """The words of the sentence that ends with this line. It can be spread over some lines."""
    first = last
    while first and last - first < 5 and not _FINISHED.search(lines[first - 1]["text"].strip()):
        first -= 1
    return " ".join(line["text"].strip() for line in lines[first : last + 1])


def _correction(left: int, kept: set[int], lines: list[dict]) -> list[tuple[int, str]]:
    """The cut sentence soon after this line that limits it or takes it back."""
    for number in range(left + 1, min(len(lines), left + 1 + CORRECTION_LINES)):
        if number in kept:
            break
        text = lines[number]["text"].strip()
        limits = number == left + 1 and LIMITS.search(text)
        if limits or TAKES_BACK.search(text) or NOT_SAYING.search(text):
            return [(number, f"A cut sentence may change the meaning: “{text}”")]
    return []


def warnings(
    before: list[int], after: list[int], lines: list[dict], also_kept: set[int] | None = None
) -> list[str]:
    """Places to listen to. These are simple word checks. They cannot prove a cut is safe.

    also_kept: lines that other parts of the same clip keep.
    """
    return [text for _, text in word_checks(before, after, lines, also_kept)]


def word_checks(
    before: list[int], after: list[int], lines: list[dict], also_kept: set[int] | None = None
) -> list[tuple[int, str]]:
    """The same as warnings(), each with the cut line that would solve it."""
    found = []
    joins = [(None, after[0])] if after else []
    joins += [(a, b) for a, b in zip(after, after[1:], strict=False) if b != a + 1]
    old = {(None, before[0])} if before else set()
    old |= set(zip(before, before[1:], strict=False))
    kept = set(after) | (also_kept or set())
    for left, right in joins:
        if (left, right) in old:
            continue
        # After a cut, "but" and "then" are only a small jump. At the start of a clip they are odd.
        opens = _LOST_START if left is None else _NEEDS_BEFORE
        if right and right - 1 not in kept and opens.search(lines[right]["text"].strip()):
            found.append(
                (right - 1, f"Starts in the middle of a thought: “{lines[right]['text'].strip()}”")
            )
        if right and right - 1 not in kept:
            lost, now = lines[right - 1]["text"].strip(), lines[right]["text"].strip()
            answer = SHORT_ANSWER.search(now) and len(now.split()) <= ANSWER_WORDS
            if lost.endswith("?") and answer:
                found.append((right - 1, f"This answer lost its question: “{lost}”"))
            elif OTHER_VOICE.search(lost):
                found.append((right - 1, f"This may be the opinion of somebody else: “{lost}”"))
            elif RESULT.search(now) and OPEN_CONDITION.search(_sentence(lines, right - 1)):
                found.append((right - 1, f"A cut sentence may change the meaning: “{lost}”"))
        if left is None:
            continue
        if right and left + 1 not in kept and is_question(lines[left]["text"]):
            # "What is your favourite film?" Now the next kept sentence sounds like the answer.
            if not is_question(lines[right]["text"]) and not is_question(lines[left + 1]["text"]):
                question = lines[left]["text"].strip()
                found.append((left + 1, f"This question lost its answer: “{question}”"))
        if _LEADS_ON.search(lines[left]["text"].strip()):
            found.append(
                (left + 1, f"Stops before the point is made: “{lines[left]['text'].strip()}”")
            )
        found += _correction(left, kept, lines)
    if (
        after
        and after[-1] + 1 < len(lines)
        and after[-1] + 1 not in kept
        and after[-1] != (before[-1] if before else None)
    ):
        found += _correction(after[-1], kept, lines)
    return found


def leftovers(after: list[int], lines: list[dict]) -> list[dict]:
    """Kept lines that belong to a cut: half a sentence, or a sentence that goes on with it.

    {"line", "text", "why"}. These are simple word checks, like warnings().
    """
    kept, found = set(after), []

    def text(number: int) -> str:
        return lines[number]["text"].strip()

    # Without punctuation nobody can see where a sentence ends.
    marked = sum(bool(_FINISHED.search(line["text"].strip())) for line in lines) >= len(lines) * 0.3
    for place, line in enumerate(after):
        before = after[place - 1] if place else None
        if line and line - 1 != before and line - 1 not in kept:
            half = marked and not _FINISHED.search(text(line - 1)) and not text(line)[:1].isupper()
            if half:
                found.append({"line": line, "text": text(line), "why": "half"})
            elif _GOES_ON.search(text(line)):
                found.append({"line": line, "text": text(line), "why": "goes on"})
        behind = after[place + 1] if place + 1 < len(after) else None
        if line + 1 < len(lines) and line + 1 != behind and line + 1 not in kept:
            broken = marked and not _FINISHED.search(text(line)) and text(line + 1)[:1].islower()
            if broken:
                found.append({"line": line, "text": text(line), "why": "no end"})
    return found


def steps(timeline: dict, proposal: dict):
    """(change, edit before, edit after) for every change that can cut something.

    The passages of a clip belong together, so they are one step without a change.
    """
    changes = proposal["changes"]
    parts = [change for change in changes if change["op"]["type"] == "keep_part"]
    if parts:
        chosen = [change["op"] for change in parts if change["accepted"]]
        if chosen:
            yield None, timeline, apply_op(timeline, {"type": "keep_only", "parts": chosen})
        return
    draft = timeline
    for change in changes:
        try:
            changed = apply_op(draft, change["op"])
        except EditError:
            continue
        if change["op"]["type"] not in ("set", "remove_parts"):
            yield change, draft, changed
        if change["accepted"]:
            draft = changed


def mark_leftovers(timeline: dict, lines: list[dict], proposal: dict) -> None:
    """Write "leftovers" to the changes, with how far an edge must move to solve each one."""
    for change in proposal["changes"]:
        change["leftovers"] = []
    for change, was, now in steps(timeline, proposal):
        old = {(item["line"], item["why"]) for item in leftovers(heard(was, lines), lines)}
        for item in leftovers(heard(now, lines), lines):
            if (item["line"], item["why"]) in old:
                continue
            line, target = item["line"], change
            if target is None:
                target = next(
                    (c for c in proposal["changes"] if c["accepted"] and line in c["added"]), None
                )
                if target is None:
                    continue
            at_end = item["why"] == "no end"
            move = {}
            if target["op"]["type"] == "keep_part":
                edge = target["added"][-1 if at_end else 0]
                if line == edge:
                    move = {"start": 0, "end": 1} if at_end else {"start": -1, "end": 0}
            elif target["op"]["type"] == "remove" and target["removed"]:
                if at_end and line + 1 == target["removed"][0]:
                    move = {"start": -1, "end": 0}
                elif not at_end and line - 1 == target["removed"][-1]:
                    move = {"start": 0, "end": 1}
            target["leftovers"].append({**item, **move})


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
            changed.get(key) == draft.get(key)
            for key in ("captions", "caption_style", "shape", "crop_x", "zooms", "color")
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
                # A cut "um" cannot change the meaning.
                "warnings": []
                if edit["op"]["type"] == "remove_parts"
                else warnings(old, new, lines),
                "accepted": edit.get("sure", True),
            }
        )
        if edit.get("sure", True):
            draft = changed
    proposal = {
        "id": uuid4().hex,
        "title": title,
        "reply": reply,
        "revision": revision,
        "changes": changes,
        "problems": problems,
        "frames_before": total_frames(timeline),
        "frames_after": total_frames(draft),
    }
    mark_leftovers(timeline, lines, proposal)
    return proposal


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
    mark_leftovers(timeline, lines, proposal)
    return proposal


def clip_with_versions(
    timeline: dict, revision: int, lines: list[dict], versions: list[dict], title: str
) -> dict:
    """The suggestion of a clip that has more versions: [{"lines": [...], "reasons": [...]}]."""
    made = [
        {
            **version,
            "seconds": round(sum(end - start for start, end in _parts(lines, version["lines"])), 1),
        }
        for version in versions
    ]
    return choose_version(timeline, lines, {"revision": revision, "title": title, "versions": made})


def _parts(lines: list[dict], kept: list[int]) -> list[tuple[float, float]]:
    return kept_ranges([{**lines[number], "line": number} for number in kept], lines)


def choose_version(timeline: dict, lines: list[dict], proposal: dict, number: int = 0) -> dict:
    """The same suggestion with another version of the clip. Changes to the old one are lost."""
    versions = proposal.get("versions") or []
    if not 0 <= number < len(versions):
        raise EditError("There is no such version.")
    version = versions[number]
    made = make_clip_proposal(
        timeline,
        proposal["revision"],
        lines,
        _parts(lines, version["lines"]),
        proposal["title"],
        version["reasons"],
    )
    made |= {"id": proposal.get("id", made["id"]), "versions": versions, "version": number}
    # Only the first version was compared with the other readings.
    return {**made, "check": version["check"]} if version.get("check") else made


def is_clip(proposal: dict | None) -> bool:
    """A suggestion for a clip: passages of the video that are kept, and nothing else."""
    changes = (proposal or {}).get("changes") or []
    return bool(changes) and all(change["op"]["type"] == "keep_part" for change in changes)


def repair_clip(
    timeline: dict, lines: list[dict], proposal: dict, back: set[int], cut: set[int]
) -> dict:
    """The same clip suggestion with these lines too, and without those lines."""
    chosen = [change for change in proposal["changes"] if change["accepted"]]
    was = {line for change in chosen for line in change["added"]}
    now = sorted((was | back) - cut)
    if not now:
        raise EditError("This would leave no speech in the clip.")
    parts = _parts(lines, now)
    reasons = []
    for start, end in parts:
        inside = {n for n in now if start <= (lines[n]["start"] + lines[n]["end"]) / 2 <= end}
        old = next((c["reason"] for c in chosen if inside.intersection(c["added"])), "")
        same = any(inside == set(change["added"]) for change in chosen)
        reasons.append(old if same or not old else f"{old}. Repaired after the review")
    made = make_clip_proposal(
        timeline, proposal["revision"], lines, parts, proposal["title"], reasons
    )
    # A passage that the user left out can still be chosen later.
    left_out = [
        change
        for change in proposal["changes"]
        if not change["accepted"] and not set(now).intersection(change["added"])
    ]
    changes = sorted([*made["changes"], *left_out], key=lambda change: change["op"]["in"])
    for number, change in enumerate(changes, 1):
        change |= {"id": number, "label": f"Keep passage {number}"}
    same = {
        name: proposal[name] for name in ("id", "reply", "versions", "version") if name in proposal
    }
    # "check" was about the old start and end. "repaired": Claude moved lines, not the user.
    return {**made, **same, "changes": changes, "repaired": True}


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
    # These answers were about the old edges.
    change.pop("meaning", None)
    proposal.pop("check", None)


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
