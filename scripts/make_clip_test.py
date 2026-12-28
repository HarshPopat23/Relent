"""Make real clips and a blind test of their cuts.

python scripts/make_clip_test.py OUTPUT_FOLDER PLAN.json

PLAN.json: [{"project": "PROJECT_ID", "request": "why hard work is a myth, 1 minute"}, ...]
For each request the clip maker chooses its lines once. Then there are two versions: "before" (only
these lines) and "after" (with the start and the stop of finish_clip()). Every cut of both versions is
in the test, mixed, without saying which version it comes from. Writes:
  clips.json    everything, for the score
  judge.txt     to paste in a chat with Claude, without any answer
  label.html    the same cuts for a person
Ollama must run with the same models as in the app. A second run goes on after a stop.
"""

import html
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dotenv import load_dotenv

# Before the other imports, because they read the models from it.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from make_real_cuts import label_page

from core import judge
from core.edges import finish_clip
from core.llm import LLMError
from core.meaning import Edit
from core.projects import Store
from core.script_generator import (
    ReelSelectionError,
    _parse_target_seconds,
    select_segments_with_info,
)
from core.summarizer import about
from core.timeline import EditError, apply_op, frame, total_frames
from core.timeline import seconds as timeline_seconds
from core.video_clipper import kept_ranges


def version(timeline: dict, lines: list[dict], kept: list[int]) -> tuple[Edit, float]:
    ranges = kept_ranges([{**lines[n], "line": n} for n in kept], lines)
    parts = [{"in": frame(timeline, start), "out": frame(timeline, end)} for start, end in ranges]
    whole = {**timeline, "clips": [{"id": 1, "in": 0, "out": timeline["length"]}]}
    made = apply_op(whole, {"type": "keep_only", "parts": parts})
    return Edit(made, lines), timeline_seconds(made, total_frames(made))


def make(store: Store, wish: dict) -> dict:
    project = store.project(wish["project"])
    if not project or not project.get("timeline"):
        raise SystemExit(f"There is no project with a video: {wish['project']}")
    result = project["result"]
    lines, began = result["segments"], time.time()
    chosen, info = select_segments_with_info(
        lines, wish["request"], about(project["name"], result.get("summary", ""))
    )
    if not chosen:
        raise RuntimeError("No matching content was found.")
    numbers = {line["start"]: n for n, line in enumerate(lines)}
    before = [numbers[line["start"]] for line in chosen]
    seconds = _parse_target_seconds(wish["request"])
    after, added = finish_clip(lines, before, wish["request"], seconds, project["name"])
    clip = {**wish, "name": html.unescape(project["name"]), "added": added, "places": {}}
    clip["topic"] = info["topic"]
    for name, kept in (("before", before), ("after", after)):
        edit, seconds = version(project["timeline"], lines, kept)
        found = judge.by_id(edit)
        clip[name] = {"lines": kept, "seconds": round(seconds, 1), "ids": list(found)}
        for key, place in found.items():
            clip["places"][key] = {
                "text": judge.rows(place, edit),
                "lines": ["..." if n < 0 else edit.text(n, keep) for n, keep in place],
                "marks": [not keep for _, keep in place],
            }
    clip["took"] = round(time.time() - began, 1)
    return clip


def write(folder: Path, clips: list[dict]) -> int:
    places = {key: place for clip in clips for key, place in clip.get("places", {}).items()}
    order = sorted(places)
    random.Random(50).shuffle(order)
    sheet = [judge.TASK] + [f"PLACE {key}\n{places[key]['text']}" for key in order]
    (folder / "judge.txt").write_text("\n\n".join(sheet), encoding="utf-8")
    cases = [
        {
            "id": key,
            "lines": places[key]["lines"],
            "marks": places[key]["marks"],
        }
        for key in order
    ]
    page = label_page(cases, "labels_user_clips.json")
    (folder / "label.html").write_text(page, encoding="utf-8")
    return len(order)


def main() -> None:
    # A Windows console cannot print every title.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    folder, plan = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text(encoding="utf-8-sig"))
    folder.mkdir(parents=True, exist_ok=True)
    saved = folder / "clips.json"
    clips = json.loads(saved.read_text(encoding="utf-8")) if saved.is_file() else []
    done = {(clip["project"], clip["request"]) for clip in clips if "error" not in clip}
    clips = [clip for clip in clips if "error" not in clip]
    store = Store(Path(__file__).resolve().parent.parent / "data" / "relent.db")
    for wish in plan:
        if (wish["project"], wish["request"]) in done:
            continue
        try:
            clip = make(store, wish)
            was, now = clip["before"], clip["after"]
            print(
                f"{clip['name'][:40]} | {wish['request']}: {was['seconds']} s, then {now['seconds']} s"
            )
        except (RuntimeError, EditError, LLMError, ReelSelectionError, ValueError) as exc:
            clip = {**wish, "error": f"{type(exc).__name__}: {exc}"}
            print(f"{wish['request']}: {clip['error']}")
        clips.append(clip)
        saved.write_text(json.dumps(clips, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{write(folder, clips)} cuts to judge in {folder}")


if __name__ == "__main__":
    main()
