"""Test the start and the stop of clips. Nobody has to label anything.

python scripts/edges_test.py OUTPUT_FOLDER TESTS.json RESULTS.json MODE[:MODEL] ...

RESULTS.json comes from topic_test.py: the lines that were chosen for each request. TESTS.json is the
same file as there. Its "starts" and "ends" are the lines where a good clip can start and stop, from
1. "learned" is true for the videos that core/edges.py was made with, so the others count most.
MODE is "off", "lines", "two" or "clips", see core/edges.py. MODEL is a model in Ollama. Without it,
the model of the app answers. Example: off lines two clips lines:qwen3.5:9b
Writes edges.json with every answer, and prints the score for every way. A second run goes on after
a stop. Ollama must run.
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

from topic_test import right_place

from core import edges
from core.llm import LLMError
from core.projects import Store
from core.script_generator import _parse_target_seconds
from core.thoughts import PROTECTS, whole_thoughts

VOTES = (1.0, 3.0, 6.0)
SHORT, LONG = 0.6, 1.25


def answer(segments: list[dict], test: dict, way: str, title: str) -> dict:
    """What the model says for one clip: {"first", "last"}, {"piece"} or {}, and the time."""
    mode, _, model = way.partition(":")
    began = time.time()
    lines = [n - 1 for n in test["lines"]]
    choice = edges.one_place(
        segments, lines, test["request"], _parse_target_seconds(test["request"])
    )
    said = edges.ask(choice, title, mode, model) if choice else {}
    return {"said": said, "took": round(time.time() - began, 1)}


def final(segments: list[dict], test: dict, said: dict, vote: float) -> list[int]:
    """The lines of the clip, made with a saved answer in the same way as in the app."""
    lines = [n - 1 for n in test["lines"]]
    choice = edges.one_place(
        segments, lines, test["request"], _parse_target_seconds(test["request"])
    )
    if choice is None:
        return whole_thoughts(segments, lines)[0]
    if "piece" in said:
        said = {"piece": tuple(said["piece"])}
    first, last = choice.best(**said, vote=vote)
    return whole_thoughts(segments, list(range(first, last + 1)), PROTECTS)[0]


def judge(segments: list[dict], test: dict, lines: list[int]) -> dict:
    parts = edges.passages(lines)
    length = sum(segments[part[-1]]["end"] - segments[part[0]]["start"] for part in parts)
    asked = _parse_target_seconds(test["request"]) or 60.0
    start, stop = lines[0] + 1 in test["starts"], lines[-1] + 1 in test["ends"]
    return {
        "start": start,
        "stop": stop,
        "both": start and stop,
        "length": SHORT * asked <= length <= LONG * asked,
        "topic": right_place(segments, lines, test),
    }


def row(name: str, found: list[dict]) -> str:
    count = len(found) or 1
    parts = [f"{sum(item[key] for item in found) / count:>7.0%}" for key in found[0]]
    return f"{name:34}{len(found):5}" + "".join(parts)


def main() -> None:
    # A Windows console cannot print every title.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    folder, ways = Path(sys.argv[1]), sys.argv[4:]
    tests, results = (json.loads(Path(p).read_text(encoding="utf-8-sig")) for p in sys.argv[2:4])
    folder.mkdir(parents=True, exist_ok=True)
    saved = folder / "edges.json"
    answers = json.loads(saved.read_text(encoding="utf-8")) if saved.is_file() else {}
    good = {(t["project"], t["request"]): t for t in tests if t.get("starts")}
    clips = [
        {**item, **good[item["project"], item["request"]]}
        for item in results
        if item.get("lines") and (item["project"], item["request"]) in good
    ]
    store = Store(Path(__file__).resolve().parent.parent / "data" / "relent.db")
    projects = {name: store.project(name) for name in {clip["project"] for clip in clips}}
    segments = {name: project["result"]["segments"] for name, project in projects.items()}
    for way in ways:
        mine = answers.setdefault(way, {})
        for number, clip in enumerate(clips, 1):
            key = f"{clip['project']}|{clip['request']}|{clip['lines']}"
            if key in mine and "error" not in mine[key]:
                continue
            try:
                name = projects[clip["project"]]["name"]
                mine[key] = answer(segments[clip["project"]], clip, way, name)
            except LLMError as exc:
                mine[key] = {"said": {}, "took": 0, "error": str(exc)}
            print(f"{way} | {number} of {len(clips)} | {mine[key]['took']} s", flush=True)
            saved.write_text(json.dumps(answers, ensure_ascii=False, indent=1), encoding="utf-8")

    print(
        f"\n{'':34}{'clips':>5}"
        + "".join(f"{x:>7}" for x in ("start", "stop", "both", "length", "topic"))
    )
    groups = {"new videos": False, "old videos": True}

    def table(name: str, lines_of) -> None:
        judged = [(clip, judge(segments[clip["project"]], clip, lines_of(clip))) for clip in clips]
        for group, learned in groups.items():
            part = [item for clip, item in judged if clip["learned"] is learned]
            if part:
                print(row(f"{name}, {group}", part))

    table("before", lambda clip: [n - 1 for n in clip["lines"]])
    table(
        "old rules",
        lambda c: whole_thoughts(segments[c["project"]], [n - 1 for n in c["lines"]])[0],
    )
    for way in ways:
        mine = answers[way]
        for vote in VOTES[:1] if way == "off" else VOTES:

            def made(clip: dict, vote: float = vote, mine: dict = mine) -> list[int]:
                key = f"{clip['project']}|{clip['request']}|{clip['lines']}"
                return final(segments[clip["project"]], clip, mine[key]["said"], vote)

            table(f"{way} x{vote:.0f}", made)
        times = [item["took"] for item in mine.values()]
        errors = sum("error" in item for item in mine.values())
        empty = sum(not item["said"] for item in mine.values())
        print(
            f"   {sum(times) / len(times):.1f} s per clip, {empty} without an answer, {errors} errors"
        )


if __name__ == "__main__":
    main()
