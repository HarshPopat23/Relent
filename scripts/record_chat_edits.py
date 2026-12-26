"""Save the raw answers of the model for chat edits, so the rules can be tested without the model.

python scripts/record_chat_edits.py REQUESTS.json OUTPUT.json

REQUESTS.json: [{"project": "id", "key": "S1", "request": "Cut ...", "at_least": [163, 170],
"at_most": [162, 172], "cut_first": [104, 112]}]. Lines count from 0. The last three can be left out.
The output has the transcript and the model's answers. It never has keys. Nothing is changed.
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import edit_chat, script_generator
from core.projects import Store
from core.review import heard, line_range, make_proposal
from core.summarizer import about
from core.timeline import apply_op


def main() -> None:
    wanted = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    store, calls = Store(Path("data") / "relent.db"), []
    ask = edit_chat.chat

    def recorded(system: str, user: str, **options) -> str:
        answer = ask(system, user, **options)
        calls.append({"system": system, "user": user, "answer": answer})
        return answer

    edit_chat.chat = script_generator.chat = recorded
    result = {"projects": {}, "requests": []}
    for item in wanted:
        project = store.project(item["project"])
        if not project:
            raise SystemExit(f"Project {item['project']} was not found.")
        content = project.get("result") or {}
        lines = content.get("segments", [])
        video = about(project["name"], content.get("summary", ""))
        result["projects"][item["project"]] = {
            "name": project["name"],
            "video": video,
            "rate": project["timeline"]["rate"],
            "length": project["timeline"]["length"],
            "lines": [{key: line[key] for key in ("start", "end", "text")} for line in lines],
        }
        # The whole video, so an edit that is already in the project changes nothing here.
        timeline = {**project["timeline"], "captions": False, "shape": "source", "crop_x": None}
        timeline["clips"] = [{"id": 1, "in": 0, "out": timeline["length"]}]
        if cut := item.get("cut_first"):
            bounds = line_range(timeline, lines, cut[0], cut[1])
            timeline = apply_op(timeline, {"type": "remove", **bounds})
        calls.clear()
        started, entry = time.monotonic(), dict(item)
        try:
            edits, reply, refused = edit_chat.plan_edits(
                item["request"], timeline, lines, video=video
            )
            proposal = make_proposal(timeline, 0, lines, edits, item["request"], reply=reply)
            entry["changes"] = [
                {key: change[key] for key in ("label", "accepted", "removed", "added", "reason")}
                for change in proposal["changes"]
            ]
            entry |= {"reply": reply, "refused": refused, "problems": proposal["problems"]}
        except Exception as exc:
            entry["error"] = str(exc)
        entry |= {
            "heard_before": heard(timeline, lines),
            "seconds": round(time.monotonic() - started, 1),
            "calls": list(calls),
        }
        result["requests"].append(entry)
        labels = [
            ("chosen: " if c["accepted"] else "offered: ") + c["label"]
            for c in entry.get("changes", [])
        ]
        print(item["key"], entry["seconds"], "s", labels or entry.get("error") or entry["reply"])
        Path(sys.argv[2]).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
