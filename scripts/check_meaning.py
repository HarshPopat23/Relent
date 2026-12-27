"""Test the meaning check with cuts that have a known answer.

python scripts/check_meaning.py CASES.json OUTPUT.json rules
python scripts/check_meaning.py CASES.json OUTPUT.json http://localhost:11434/v1 qwen3.5:4b
python scripts/check_meaning.py CASES.json OUTPUT.json https://api.groq.com/openai/v1 qwen/qwen3.8-27b --pause 25

CASES.json: [{"id": "H01", "lines": ["...", "..."], "cut": [1, 1], "changed": true, "rule": "condition",
"lost_line": 1}]. Lines count from 0. See scripts/meaning_cases.json.
The key comes from MEANING_API_KEY in .env. It is never printed or saved.
The output has every answer. Start the same command again to go on after a rate limit.
"""

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from core import meaning
from core.llm import LLMError, Service, chat
from core.review import warnings


def _old_and_new(case: dict) -> tuple[list[int], list[int]]:
    old = list(range(len(case["lines"])))
    return old, [line for line in old if not case["cut"][0] <= line <= case["cut"][1]]


def _run_rules(case: dict, lines: list[dict]) -> dict:
    found = warnings(*_old_and_new(case), lines)
    return {"found": [{"text": text} for text in found]}


def _run_model(case: dict, lines: list[dict], model: Service) -> dict:
    found, answers = [], []
    for place in meaning.places(*_old_and_new(case)):
        raw = chat(
            meaning.RULES.read_text(encoding="utf-8"),
            meaning.listing(place, lines),
            temperature=0,
            json_schema=meaning.SCHEMA,
            local_limit=300,
            service=model,
            effort="medium",
        )
        answers.append(raw)
        if finding := meaning.read_answer(raw, place):
            found.append(finding)
    return {"found": found, "answers": answers}


def summary(results: list[dict]) -> dict:
    done = [result for result in results if "error" not in result]
    harmful = [result for result in done if result["changed"]]
    harmless = [result for result in done if not result["changed"]]
    with_line = [r for r in harmful if any(f.get("line") == r["lost_line"] for f in r["found"])]
    return {
        "harmful": len(harmful),
        "caught": sum(bool(result["found"]) for result in harmful),
        "caught_with_the_right_line": len(with_line),
        "harmless": len(harmless),
        "false_warnings": sum(bool(result["found"]) for result in harmless),
        "errors": len(results) - len(done),
        "seconds_each": round(sum(r["seconds"] for r in done) / max(1, len(done)), 1),
        "missed": [result["id"] for result in harmful if not result["found"]],
        "wrongly_warned": [result["id"] for result in harmless if result["found"]],
    }


def main() -> None:
    arguments = sys.argv[1:]
    pause = 0.0
    if "--pause" in arguments:
        at = arguments.index("--pause")
        pause = float(arguments[at + 1])
        del arguments[at : at + 2]
    cases = json.loads(Path(arguments[0]).read_text(encoding="utf-8"))
    output = Path(arguments[1])
    model = None
    if arguments[2] != "rules":
        model = Service(arguments[2], os.getenv("MEANING_API_KEY", "").strip(), arguments[3])
    name = model.model if model else "rules"
    results = {}
    if output.is_file():
        saved = json.loads(output.read_text(encoding="utf-8"))
        if saved["model"] != name:
            raise SystemExit(
                f"{output} has the answers of {saved['model']}. Use another file name."
            )
        results = {r["id"]: r for r in saved["results"] if "error" not in r}
    first = True
    for case in cases:
        if case["id"] in results:
            continue
        if not first and pause:
            time.sleep(pause)
        first = False
        lines = [{"text": text} for text in case["lines"]]
        started, result = time.monotonic(), dict(case)
        try:
            result |= _run_model(case, lines, model) if model else _run_rules(case, lines)
        except LLMError as exc:
            result |= {"error": str(exc), "found": []}
        result["seconds"] = round(time.monotonic() - started, 1)
        results[case["id"]] = result
        right = "error" not in result and bool(result["found"]) == case["changed"]
        mark = "ERROR" if "error" in result else "RIGHT" if right else "WRONG"
        print(case["id"], mark, result.get("error", ""), f"{result['seconds']} s", flush=True)
        ordered = [results[c["id"]] for c in cases if c["id"] in results]
        data = {"model": name, "summary": summary(ordered), "results": ordered}
        output.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    ordered = [results[case["id"]] for case in cases]
    print(json.dumps(summary(ordered), indent=1))


if __name__ == "__main__":
    main()
