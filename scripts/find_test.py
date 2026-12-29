"""Can a local model find a clip when it reads the whole transcript? Nobody has to label anything.

python scripts/find_test.py OUTPUT_FOLDER TESTS.json MODEL ...

Each request goes to the model with the same sheet that "Find with Claude" makes in the app, so the
score can be compared with Claude. The model first answers alone, without the rules of core/edges.py.
TESTS.json is the same file as for topic_test.py and edges_test.py.
Writes find.json with every answer, and prints the score. A second run goes on after a stop.
Ollama must run, with OLLAMA_CONTEXT_LENGTH=8192.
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

from core import finder
from core.llm import LLM_API_KEY, LLM_BASE_URL, LLMError, Service, chat
from core.projects import Store
from core.script_generator import _parse_target_seconds

ROOM = 8192
# The answer needs some room too.
ANSWER_TOKENS = 300
NOTHING = dict.fromkeys(("start", "stop", "both", "length", "topic"), False)


def tokens(text: str) -> int:
    """About how many tokens: one for a digit or a sign, and a little more than one for a word."""
    signs = sum(not char.isspace() and not char.isalpha() for char in text)
    return signs + round(
        1.2 * sum(word.strip("[]()").isalpha() or len(word) > 5 for word in text.split())
    )


def schema(segments: list[dict], request: str) -> dict:
    line = {"type": "integer"}
    piece = {
        "type": "object",
        "properties": {"first": line, "last": line},
        "required": ["first", "last"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "request": {"type": "string", "enum": [finder.request_id(segments, request)]},
            "versions": {"type": "array", "items": piece, "maxItems": 3},
        },
        "required": ["request", "versions"],
        "additionalProperties": False,
    }


def answer(segments: list[dict], request: str, title: str, model: str) -> dict:
    """{"versions": the pieces with lines from 1, "took": seconds}, or {"error": ...}."""
    seconds, began = _parse_target_seconds(request), time.time()
    text = finder.sheet(segments, request, seconds, title)
    if tokens(text) + ANSWER_TOKENS > ROOM:
        return {"error": "too long"}
    try:
        raw = chat(
            "",
            text,
            temperature=0,
            json_schema=schema(segments, request),
            local_limit=ANSWER_TOKENS,
            service=Service(LLM_BASE_URL, LLM_API_KEY, model),
        )
        found = finder.read_answer(raw, segments, request, seconds)
    except (LLMError, finder.FindError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}", "took": round(time.time() - began, 1)}
    pieces = [[lines[0] + 1, lines[-1] + 1] for lines in found]
    return {"versions": pieces, "took": round(time.time() - began, 1)}


def score(tests: list[dict], answers: dict, lines_of: dict) -> str:
    """Tests that were too long for the model are counted apart. Other errors are wrong answers."""
    said = [(test, answers[key(test)]) for test in tests if key(test) in answers]
    long = sum(item.get("error") == "too long" for _, item in said)
    said = [(test, item) for test, item in said if item.get("error") != "too long"]
    absent = [item for test, item in said if "first" not in test]
    judged, one_of_three = [], 0
    for test, item in said:
        if not test.get("starts"):
            continue
        found = [
            judge(lines_of[test["project"]], test, list(range(a - 1, b)))
            for a, b in item.get("versions") or []
        ]
        judged.append(found[0] if found else NOTHING)
        one_of_three += any(version["both"] for version in found)
    count, times = len(judged) or 1, [item["took"] for _, item in said if "took" in item]
    errors = sum("error" in item for _, item in said)
    none = sum(item.get("versions") == [] for item in absent)
    return "\n".join(
        [
            f"  requests that are in the video: {len(judged)}",
            *(f"  good {name}: {sum(j[name] for j in judged) / count:.0%}" for name in NOTHING),
            f"  start and stop good in one of three versions: {one_of_three / count:.0%}",
            f"  not in the video, and the model says so: {none} of {len(absent)}",
            f"  too long for the model: {long}, errors: {errors}, "
            f"{sum(times) / (len(times) or 1):.1f} s per request",
        ]
    )


def key(test: dict) -> str:
    return f"{test['project']}|{test['request']}"


def main() -> None:
    # A Windows console cannot print every title.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    folder, models = Path(sys.argv[1]), sys.argv[3:]
    tests = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8-sig"))
    # One video after another: then Ollama keeps the transcript, and only the request is new.
    tests.sort(key=lambda test: test["project"])
    folder.mkdir(parents=True, exist_ok=True)
    saved = folder / "find.json"
    answers = json.loads(saved.read_text(encoding="utf-8")) if saved.is_file() else {}
    store = Store(Path(__file__).resolve().parent.parent / "data" / "relent.db")
    projects = {name: store.project(name) for name in {test["project"] for test in tests}}
    missing = [name for name, project in projects.items() if not project]
    if missing:
        raise SystemExit(f"These projects are not on this computer: {', '.join(missing)}")
    lines_of = {name: project["result"]["segments"] for name, project in projects.items()}
    for model in models:
        mine = answers.setdefault(model, {})
        for number, test in enumerate(tests, 1):
            old = mine.get(key(test))
            if old and old.get("error", "too long") == "too long":
                continue
            title = projects[test["project"]]["name"]
            made = answer(lines_of[test["project"]], test["request"], title, model)
            mine[key(test)] = made
            shown = made.get("error") or made["versions"]
            print(f"{model} | {number} of {len(tests)} | {test['request']}: {shown}", flush=True)
            saved.write_text(json.dumps(answers, ensure_ascii=False, indent=1), encoding="utf-8")
    for model in models:
        print(f"\n{model}\n{score(tests, answers[model], lines_of)}")


if __name__ == "__main__":
    main()
