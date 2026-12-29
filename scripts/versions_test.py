"""How good are the versions of a clip, and can you trust the word "Sure"? No labels, no videos.

python scripts/versions_test.py OUTPUT_FOLDER TESTS.json RESULTS.json

TESTS.json and RESULTS.json are the files of topic_test.py: the requests, and the lines that the
search chose. From there it does the same as the app: a second reading of the video, the start and
the stop, three versions, and "Sure" or "Please check".
Writes versions.json, and prints the score. A second run goes on after a stop.
Set EDGE_MODEL first, as in the app. Ollama must run, with OLLAMA_CONTEXT_LENGTH=8192.
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dotenv import load_dotenv

# Before the other imports, because they read the models from it.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from edges_test import judge

from core import edges, finder
from core.llm import LLM_MODEL
from core.projects import Store
from core.script_generator import _parse_target_seconds

SIGNS = (
    ("sure", lambda item: item["sure"]),
    ("please check", lambda item: item["sure"] is False),
    ("  another place or topic", lambda item: item["sure"] is False and _far(item["why"])),
    ("no sign", lambda item: item["sure"] is None),
)


def _far(why: str) -> bool:
    return "agrees on the place" not in why and "is long" not in why


def answer(lines: list[dict], request: str, title: str, chosen: list[int]) -> dict:
    """What the app shows, with lines from 1."""
    seconds, began = _parse_target_seconds(request), time.time()
    readings = finder.second_readings(lines, request, seconds, title, chosen)
    read = time.time()
    places = tuple(reading.piece for reading in readings if reading.piece)
    found = []
    if chosen or places:
        found = edges.clip_versions(lines, chosen, request, seconds, title, places)
    sign = (finder.check(found[0], readings) if found else None) or {"sure": None, "why": ""}
    return {
        "versions": [[item.lines[0] + 1, item.lines[-1] + 1, item.read] for item in found],
        "readings": [
            [*([line + 1 for line in item.piece] if item.piece else [0, 0]), item.whole]
            for item in readings
        ],
        **sign,
        "took": [round(read - began, 1), round(time.time() - read, 1)],
    }


def score(tests: list[dict], answers: dict, lines_of: dict) -> str:
    rows, absent = [], []
    for test in tests:
        item = answers.get(key(test))
        if not item:
            continue
        if "first" not in test:
            absent.append(item)
        elif test.get("starts"):
            lines = lines_of[test["project"]]
            good = [judge(lines, test, list(range(a - 1, b))) for a, b, _ in item["versions"]]
            rows.append((test, item, good))

    def share(chosen: list, count: int, name: str = "both") -> str:
        right = sum(any(one[name] for one in good[:count]) for _, _, good in chosen)
        return f"{right} of {len(chosen)} ({right / (len(chosen) or 1):.0%})"

    new = [row for row in rows if not row[0].get("learned")]
    text = [
        f"good start and stop, version 1: {share(rows, 1)}, new videos {share(new, 1)}",
        f"good start and stop, one of 3:  {share(rows, 3)}, new videos {share(new, 3)}",
        f"right topic, version 1: {share(rows, 1, 'topic')}",
        "version 1, by its sign:",
        *(f"  {name}: {share([row for row in rows if fits(row[1])], 1)}" for name, fits in SIGNS),
        f"not in the video, and no clip: {sum(not item['versions'] for item in absent)}"
        f" of {len(absent)}, but called sure: {sum(bool(item['sure']) for item in absent)}",
    ]
    times = [item["took"] for item in answers.values()]
    first, second = (sum(took[n] for took in times) / (len(times) or 1) for n in (0, 1))
    text.append(f"seconds per clip: second reading {first:.1f}, start and stop {second:.1f}")
    return "\n".join(text)


def key(test: dict) -> str:
    return f"{test['project']}|{test['request']}"


def main() -> None:
    # A Windows console cannot print every title.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    folder = Path(sys.argv[1])
    tests, results = (
        json.loads(Path(name).read_text(encoding="utf-8-sig")) for name in sys.argv[2:4]
    )
    chosen = {key(item): [line - 1 for line in item.get("lines") or []] for item in results}
    tests = sorted((test for test in tests if key(test) in chosen), key=lambda t: t["project"])
    folder.mkdir(parents=True, exist_ok=True)
    saved = folder / "versions.json"
    answers = json.loads(saved.read_text(encoding="utf-8")) if saved.is_file() else {}
    store = Store(Path(__file__).resolve().parent.parent / "data" / "relent.db")
    projects = {name: store.project(name) for name in {test["project"] for test in tests}}
    missing = [name for name, project in projects.items() if not project]
    if missing:
        raise SystemExit(f"These projects are not on this computer: {', '.join(missing)}")
    lines_of = {name: project["result"]["segments"] for name, project in projects.items()}
    print(f"models: {LLM_MODEL}, {edges.EDGE_MODEL or 'EDGE_MODEL is empty'}, {len(tests)} tests")
    for number, test in enumerate(tests, 1):
        if key(test) in answers:
            continue
        title = projects[test["project"]]["name"]
        made = answer(lines_of[test["project"]], test["request"], title, chosen[key(test)])
        answers[key(test)] = made
        shown = [f"{first}-{last}" for first, last, _ in made["versions"]]
        print(
            f"{number} of {len(tests)} | {test['request']}: {shown} sure: {made['sure']}",
            flush=True,
        )
        saved.write_text(json.dumps(answers, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n" + score(tests, answers, lines_of))


if __name__ == "__main__":
    main()
