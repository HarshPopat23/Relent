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
from core.review import line_range, make_proposal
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

    for number, request, start_cut in REQUESTS:
        tl = deepcopy(cut_tl if start_cut else full_tl)
        started = time.monotonic()
        try:
            edits, reply, refused = plan_edits(request, tl, lines, video=video)
            proposal = make_proposal(tl, 0, lines, edits, request, reply=reply)
            elapsed = time.monotonic() - started
        except Exception as exc:
            elapsed = time.monotonic() - started
            print(f"\n[{number}] {request}\n  ERROR ({elapsed:.1f}s): {exc}")
            continue

        print(f"\n[{number}] {request} ({elapsed:.1f}s)")
        print(f"  reply: {reply}")
        print(f"  refused: {refused}")
        print(f"  problems: {proposal['problems']}")
        print(f"  changes ({len(proposal['changes'])}):")
        for c in proposal["changes"]:
            print(f"    - {c['label']} | reason={c['reason']} | op={c['op']}")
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


if __name__ == "__main__":
    main()
