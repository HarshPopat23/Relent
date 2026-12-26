"""Evaluate chat-driven edits on the saved Obama school speech project without saving changes."""

import os
import sys
import time
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from core.edit_chat import plan_edits
from core.projects import Store
from core.review import apply_accepted, heard, line_range, make_proposal
from core.summarizer import about
from core.timeline import apply_op

PROJECT_ID = os.getenv("RELENT_CHECK_PROJECT_ID", "9632c7f4a376464a9b4617d03493b655")

REQUESTS = [
    (1, "Cut the part about his mother teaching him early in the morning.", False),
    (2, "Cut the greeting at the start.", False),
    (3, "Keep only the part about not giving up.", False),
    (4, "Keep only the opening and the ending.", False),
    (5, "Remove everything about washing hands and the flu.", False),
    (6, "Cut the stories about Jazmin, Andoni and Shantell.", False),
    (7, "Cut the part about parents and teachers and their responsibility.", False),
    (8, "Keep the part about J.K. Rowling and Michael Jordan.", False),
    (9, "Add captions.", False),
    (10, "Make it vertical for Instagram and add captions.", False),
    (11, "Cut the part about football rules.", False),
    (12, "Add happy music.", False),
    (13, "Make it better.", False),
    (14, "Delete everything.", False),
    (15, "Bring back the part about his mother.", True),
]


# The lines (from 0) that may be cut, kept or brought back. "at least" must all be there and
# "at most" is the limit, because the border of a story is a matter of taste.
EXPECTED = {
    1: ("removed", range(2, 7), range(0, 8)),
    3: ("kept", range(104, 108), range(98, 113)),
    4: ("kept", [0, 1, 2, 126, 127], [*range(0, 12), *range(114, 128)]),
    7: ("removed", range(118, 120), range(114, 124)),
    8: ("kept", range(76, 83), range(74, 88)),
    15: ("added", range(2, 7), range(0, 8)),
}
SETTINGS = {9: {"captions": True}, 10: {"captions": True, "shape": "vertical"}}


def mark(number: int, before: dict, proposal: dict, lines: list) -> str:
    """RIGHT, PARTLY, WRONG or ASKED. Only what is chosen for the user counts, not the reply.

    ASKED: nothing wrong is chosen, and the right part is offered as "Maybe". The user decides.
    """
    chosen = [change for change in proposal["changes"] if change["accepted"]]
    if number in EXPECTED and proposal["changes"] and not chosen:
        kind, at_least, at_most = EXPECTED[number]
        for change in proposal["changes"]:
            offer = {**proposal, "changes": [{**change, "accepted": True}]}
            after, _ = apply_accepted(before, offer)
            old, new = set(heard(before, lines)), set(heard(after, lines))
            got = {"removed": old - new, "added": new - old, "kept": new}[kind]
            if got & set(at_least) and len(got - set(at_most)) <= 5:
                return "ASKED"
    after, _ = apply_accepted(before, proposal)
    old, new = set(heard(before, lines)), set(heard(after, lines))
    if number in SETTINGS:
        same = all(after[key] == value for key, value in SETTINGS[number].items())
        return "RIGHT" if same and old == new else "WRONG"
    if number not in EXPECTED:
        return "RIGHT" if old == new else "WRONG"
    kind, at_least, at_most = EXPECTED[number]
    got = {"removed": old - new, "added": new - old, "kept": new if old != new else set()}[kind]
    if set(at_least) <= got <= set(at_most):
        return "RIGHT"
    return "PARTLY" if got & set(at_least) and len(got - set(at_most)) <= 5 else "WRONG"


def main() -> None:
    data_dir = Path(os.getenv("RELENT_DATA_DIR") or "data")
    store = Store(data_dir / "relent.db")
    project = store.project(PROJECT_ID)
    if not project:
        raise SystemExit(f"Project {PROJECT_ID} not found in {data_dir / 'relent.db'}.")

    lines = (project.get("result") or {}).get("segments", [])
    summary = (project.get("result") or {}).get("summary", "")
    video = about(project["name"], summary)
    print(f"PROJECT: {project['name']} ({PROJECT_ID})")
    print(f"VIDEO ABOUT: {video}")
    print(f"LINES: {len(lines)}")
    full_tl = project["timeline"]
    # Find lines mentioning "mother" or "4:30" for request #15's pre-cut timeline.
    mother_ids = [
        i
        for i, line in enumerate(lines)
        if "mother" in line["text"].lower() or "4:30" in line["text"]
    ]
    cut_tl = deepcopy(full_tl)
    if mother_ids:
        bounds = line_range(cut_tl, lines, min(mother_ids), max(mother_ids))
        cut_tl = apply_op(cut_tl, {"type": "remove", **bounds})

    marks = {}
    for number, request, start_cut in REQUESTS:
        tl = deepcopy(cut_tl if start_cut else full_tl)
        started = time.monotonic()
        try:
            edits, reply, refused = plan_edits(request, tl, lines, video=video)
            proposal = make_proposal(tl, 0, lines, edits, request, reply=reply)
            elapsed = time.monotonic() - started
        except Exception as exc:
            elapsed = time.monotonic() - started
            marks[number] = "WRONG"
            print(f"\n[{number}] {request}\n  ERROR ({elapsed:.1f}s): {exc}")
            continue

        print(f"\n[{number}] {request} ({elapsed:.1f}s)")
        marks[number] = mark(number, tl, proposal, lines)
        print(f"  mark: {marks[number]}")
        print(f"  reply: {reply}")
        print(f"  refused: {refused}")
        print(f"  problems: {proposal['problems']}")
        print(f"  changes ({len(proposal['changes'])}):")
        for c in proposal["changes"]:
            print(
                f"    - chosen={c['accepted']} {c['label']} | reason={c['reason']} | op={c['op']}"
            )
            if c["removed"]:
                idxs = c["removed"]
                print(
                    f"      removed ({len(idxs)}): indices={idxs[0]}..{idxs[-1]} all={idxs}\n"
                    f"        first [{idxs[0]}]: {lines[idxs[0]]['text']}\n"
                    f"        last  [{idxs[-1]}]: {lines[idxs[-1]]['text']}"
                )
            if c["added"]:
                idxs = c["added"]
                print(
                    f"      added ({len(idxs)}): indices={idxs[0]}..{idxs[-1]} all={idxs}\n"
                    f"        first [{idxs[0]}]: {lines[idxs[0]]['text']}\n"
                    f"        last  [{idxs[-1]}]: {lines[idxs[-1]]['text']}"
                )
            if c["warnings"]:
                print(f"      warnings: {c['warnings']}")

    print("\nMARKS")
    for number, request, _ in REQUESTS:
        print(f"  {number:2}. {marks[number]:6} {request}")
    for name in ("RIGHT", "ASKED", "PARTLY", "WRONG"):
        print(f"{name}: {sum(value == name for value in marks.values())} of {len(REQUESTS)}")


if __name__ == "__main__":
    main()
