"""How good are the versions of a clip, and can you trust the word "Sure"? No labels, no videos.

python scripts/versions_test.py OUTPUT_FOLDER TESTS.json RESULTS.json
python scripts/versions_test.py OUTPUT_FOLDER TESTS.json RESULTS.json --again VERSIONS.json

--again uses the second readings of an older versions.json, so only the start and the stop are asked
again. That takes minutes and not hours.

TESTS.json and RESULTS.json are the files of topic_test.py: the requests, and the lines that the
search chose. From there it does the same as the app: a second reading of the video, the start and
the stop, three versions, and "Sure" or "Please check".
Writes versions.json, and prints the score. A second run goes on after a stop.
It also shows the score with only one second reading (SECOND_READING=one), and the time of each step.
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
    ("  moved by the readings", lambda item: "better one" in item["why"]),
    ("no sign", lambda item: item["sure"] is None),
)


def _far(why: str) -> bool:
    return not any(words in why for words in ("agrees on the place", "is long", "better one"))


def shown(lines, chosen, request: str, seconds, title: str, readings: list) -> dict:
    """The versions and the sign with these readings, as in the app, with lines from 1."""
    places = tuple(reading.piece for reading in readings if reading.piece)
    found, moved = [], False
    if chosen or places:
        found = edges.clip_versions(lines, chosen, request, seconds, title, places)
        found, moved = finder.better_first(lines, found, readings, request, seconds, title)
    sign = finder.check(found[0], readings, moved) if found else None
    return {
        "versions": [[item.lines[0] + 1, item.lines[-1] + 1, item.read] for item in found],
        "moved": moved,
        **(sign or {"sure": None, "why": ""}),
    }


def answer(
    lines: list[dict], request: str, title: str, chosen: list[int], old: dict | None = None
) -> dict:
    """What the app shows with both readings, and in "one" what it shows with only the best model."""
    seconds = _parse_target_seconds(request)
    readings, times = [], []
    if old:
        # The best model is the first one there.
        readings = [
            finder.Reading((first - 1, last - 1) if first else None, whole)
            for first, last, whole in reversed(old["readings"])
        ]
    for model in finder.reading_models() if finder.SECOND_READING and not old else []:
        began = time.time()
        readings.append(finder.read_again(lines, request, seconds, title, chosen, model))
        times.append(round(time.time() - began, 1))
    # The best model first, as in the app.
    best = readings[-1:]
    readings = [reading for reading in reversed(readings) if reading]
    said, real = {}, edges.ask

    def ask(choice, *more, **options) -> dict:
        # Both ways need the same answer of the model, so it is asked only once.
        key = choice.low, choice.high, tuple(choice.chosen)
        if key not in said:
            said[key] = real(choice, *more, **options)
        return said[key]

    asked = lines, chosen, request, seconds, title
    edges.ask = ask
    try:
        began = time.time()
        both = shown(*asked, readings)
        took = round(time.time() - began, 1)
        one = None
        if len(readings) == 2 and all(best):
            finder.ONE_READING = True
            one = shown(*asked, best)
    finally:
        edges.ask, finder.ONE_READING = real, False
    return {
        **both,
        "one": one,
        "readings": [
            [*([line + 1 for line in item.piece] if item.piece else [0, 0]), item.whole]
            for item in readings
        ],
        "took": [*times, took],
    }


def score(tests: list[dict], answers: dict, lines_of: dict) -> str:
    text = [part(tests, answers, lines_of)]
    ones = {name: item["one"] for name, item in answers.items() if item.get("one")}
    if ones:
        text += ["", "The same with only one second reading, of the best model:"]
        text.append(part(tests, ones, lines_of))
    times = [item["took"] for item in answers.values()]
    steps = max(map(len, times), default=0)
    names = ["start and stop"]
    names = [f"reading {n + 1}" for n in range(steps - 1)] + names
    whole = [took for took in times if len(took) == steps]
    middle = [sorted(took[n] for took in whole)[len(whole) // 2] for n in range(steps)]
    text += ["", "seconds per clip, the middle one: "]
    text[-1] += ", ".join(f"{name} {time}" for name, time in zip(names, middle, strict=True))
    return "\n".join(text)


def part(tests: list[dict], answers: dict, lines_of: dict) -> str:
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
    return "\n".join(text)


def key(test: dict) -> str:
    return f"{test['project']}|{test['request']}"


def main() -> None:
    # A Windows console cannot print every title.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    folder = Path(sys.argv[1])
    old = {}
    if "--again" in sys.argv:
        name = Path(sys.argv[sys.argv.index("--again") + 1])
        old = json.loads(name.read_text(encoding="utf-8"))
        if name.resolve() == (folder / "versions.json").resolve():
            raise SystemExit("Give another OUTPUT_FOLDER, or the old answers are lost.")
    tests, results = (
        json.loads(Path(name).read_text(encoding="utf-8-sig")) for name in sys.argv[2:4]
    )
    chosen = {key(item): [line - 1 for line in item.get("lines") or []] for item in results}
    tests = sorted((test for test in tests if key(test) in chosen), key=lambda t: t["project"])
    if old:
        tests = [test for test in tests if key(test) in old]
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
        made = answer(
            lines_of[test["project"]], test["request"], title, chosen[key(test)], old.get(key(test))
        )
        answers[key(test)] = made
        places = [f"{first}-{last}" for first, last, _ in made["versions"]]
        print(
            f"{number} of {len(tests)} | {test['request']}: {places} sure: {made['sure']}",
            flush=True,
        )
        saved.write_text(json.dumps(answers, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n" + score(tests, answers, lines_of))


if __name__ == "__main__":
    main()
