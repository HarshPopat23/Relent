"""Test whether clips are about what the user asked for. Nobody has to label anything.

python scripts/topic_test.py OUTPUT_FOLDER TESTS.json

TESTS.json: [{"group": "new", "project": "PROJECT_ID", "request": "the gym story, 30 seconds",
"first": 64, "last": 76}, ...]. first and last are the transcript lines that the clip must have,
counted from 1. A test without them is about something that the video does not talk about, so the
right answer is no clip. No video is made. Only the choice of the lines is tested, so the exact
start and end of a clip are not part of the score.
Writes results.json, with what every step chose, and prints the score.
Ollama must run with the same models as in the app. A second run goes on after a stop.
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

# Before the other imports, because they read the models from it.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from core.llm import LLMError
from core.projects import Store
from core.script_generator import (
    DURATION_TOLERANCE,
    ReelSelectionError,
    _parse_target_seconds,
    select_segments_with_info,
)
from core.summarizer import about

# The clip must have half of the right lines, or half of its own length of them.
NEEDED = 0.5
GOAL = 0.9


def right_place(lines: list[dict], chosen: list[int], test: dict) -> bool:
    """Is the clip about the request? Without right lines, only an empty clip is right."""
    if "first" not in test:
        return not chosen
    right = set(range(test["first"] - 1, test["last"]))

    def seconds(numbers: set[int]) -> float:
        return sum(lines[n]["end"] - lines[n]["start"] for n in numbers if n < len(lines))

    target = _parse_target_seconds(test["request"]) or 60.0
    # The pauses between the lines are not speech, so a full clip has a little less of it.
    room = target * (1 + DURATION_TOLERANCE) * 0.9
    return seconds(right & set(chosen)) >= NEEDED * min(seconds(right), room)


def run(store: Store, test: dict) -> dict:
    project = store.project(test["project"])
    if not project or not project.get("result"):
        raise SystemExit(f"There is no project with a transcript: {test['project']}")
    lines, began = project["result"]["segments"], time.time()
    chosen, info = select_segments_with_info(
        lines, test["request"], about(project["name"], project["result"].get("summary", ""))
    )
    kept = [line["line"] for line in chosen]
    return {
        **test,
        "model_lines": [n + 1 for n in info["model_lines"]],
        "lines": [n + 1 for n in kept],
        "moved": info["topic"],
        "model_right": right_place(lines, info["model_lines"], test),
        "right": right_place(lines, kept, test),
        "text": " ".join(lines[n]["text"].strip() for n in kept),
        "took": round(time.time() - began, 1),
    }


def score(results: list[dict]) -> str:
    """The score of every group, before and after the check of the topic."""
    rows = [f"{'':12}{'tests':>6}{'model alone':>14}{'with check':>13}{'errors':>8}"]
    groups = [*dict.fromkeys(item["group"] for item in results), "all"]
    for group in groups:
        found = [item for item in results if group in ("all", item["group"])]
        model = sum(item.get("model_right", False) for item in found)
        right = sum(item.get("right", False) for item in found)
        errors = sum("error" in item for item in found)
        rows.append(
            f"{group:12}{len(found):6}{f'{model} ({model / len(found):.0%})':>14}"
            f"{f'{right} ({right / len(found):.0%})':>13}{errors:8}"
        )
    for reason in ("words", "late", "agreed"):
        moved = [item for item in results if item.get("moved") == reason]
        fixed = sum(item["right"] and not item["model_right"] for item in moved)
        broken = sum(item["model_right"] and not item["right"] for item in moved)
        rows.append(f"moved by {reason}: {len(moved)}, fixed {fixed}, broken {broken}")
    return "\n".join([*rows, f"Goal: {GOAL:.0%} right with the check"])


def main() -> None:
    # A Windows console cannot print every title.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    folder, tests = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text(encoding="utf-8-sig"))
    folder.mkdir(parents=True, exist_ok=True)
    saved = folder / "results.json"
    results = json.loads(saved.read_text(encoding="utf-8")) if saved.is_file() else []
    results = [item for item in results if "error" not in item]
    done = {(item["project"], item["request"]) for item in results}
    store = Store(Path(__file__).resolve().parent.parent / "data" / "relent.db")
    for number, test in enumerate(tests, 1):
        if (test["project"], test["request"]) in done:
            continue
        try:
            item = run(store, test)
        except (LLMError, ReelSelectionError) as exc:
            item = {**test, "error": f"{type(exc).__name__}: {exc}"}
        results.append(item)
        state = item.get("error") or ("right" if item["right"] else "WRONG")
        moved = f", moved by {item['moved']}" if item.get("moved") else ""
        print(f"{number} of {len(tests)} | {test['request']}: {state}{moved}", flush=True)
        saved.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(score(results))


if __name__ == "__main__":
    main()
