"""Test the meaning check with cuts that have a known answer.

python scripts/check_meaning.py CASES.json OUTPUT.json rules
python scripts/check_meaning.py CASES.json OUTPUT.json http://localhost:11434/v1 qwen3.5:4b --mode confirm
python scripts/check_meaning.py score LABELS.json OUTPUT.json [OUTPUT.json ...] [--rules RULES.json]

--mode one, confirm, guided or claims (see core/meaning.py). confirm also shows what "one" would say.
--second MODEL: another model on the same address for the last question of confirm and guided.
--first FILE: use the first answers of an older output, so only the last question is asked.
--rules: also count the warnings of the word checks, because the app shows both.
--think: let the model think first. --pause N: wait N seconds between cuts, for online services.
CASES.json: [{"id": "H01", "lines": ["...", "..."], "cut": [1, 1], "changed": true, "rule": "condition",
"lost_line": 1}]. Lines count from 0. See scripts/meaning_cases.json. Without "changed", the answers
are saved and can be scored later with LABELS.json: {"answers": {"N01": "changed", "N02": "same"}}.
The key comes from MEANING_API_KEY in .env. It is never printed or saved.
The output has every answer. Start the same command again to go on after an error.
"""

import json
import os
import sys
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from core import meaning
from core.llm import LLMError, Service
from core.review import leftovers, warnings
from core.timeline import new_timeline


def _edit(case: dict) -> tuple[list[dict], meaning.Edit]:
    speakers = case.get("speakers") or [None] * len(case["lines"])
    lines = [
        {"start": n * 2.0, "end": n * 2.0 + 2, "text": text, "speaker": who}
        for n, (text, who) in enumerate(zip(case["lines"], speakers, strict=True))
    ]
    first, last = case["cut"]
    parts = [(0, first), (last + 1, len(lines))]
    clips = [{"id": n, "in": a * 50, "out": b * 50} for n, (a, b) in enumerate(parts) if a < b]
    return lines, meaning.Edit(
        {**new_timeline(Fraction(25), len(lines) * 2), "clips": clips}, lines
    )


def run(case: dict, model: Service | None, way: str, old: dict | None = None) -> dict:
    lines, edit = _edit(case)
    if model is None:
        old = list(range(len(lines)))
        texts = warnings(old, edit.kept, lines)
        return {
            "found": [{"text": text} for text in texts],
            "leftovers": [item["text"] for item in leftovers(edit.kept, lines)],
        }
    found, answers = [], []
    for number, place in enumerate(meaning.places(edit)):
        log: list = []
        saved = (old or {}).get("answers", [])
        first = saved[number][0] if number < len(saved) and saved[number] else None
        if finding := meaning.judge(place, edit, model, way, log, first):
            found.append({**finding, "line": place[finding["row"] - 1][0]})
        answers.append(log)
    return {"found": found, "answers": answers}


def summary(results: list[dict]) -> dict:
    done = [r for r in results if "error" not in r and r.get("changed") is not None]
    harmful = [result for result in done if result["changed"]]
    harmless = [result for result in done if not result["changed"]]
    with_line = [
        r
        for r in harmful
        if r.get("lost_line") is not None
        and any(f.get("line") == r["lost_line"] for f in r["found"])
    ]
    return {
        "harmful": len(harmful),
        "caught": sum(bool(result["found"]) for result in harmful),
        "caught_with_the_right_line": len(with_line),
        "harmless": len(harmless),
        "false_warnings": sum(bool(result["found"]) for result in harmless),
        "without_a_label": len([r for r in results if r.get("changed") is None]),
        "errors": len([r for r in results if "error" in r]),
        "seconds_each": round(sum(r["seconds"] for r in results) / max(1, len(results)), 1),
        "missed": [result["id"] for result in harmful if not result["found"]],
        "wrongly_warned": [result["id"] for result in harmless if result["found"]],
    }


def first_question_only(results: list[dict]) -> list[dict]:
    """What mode "one" says: a "confirm" run has its answers too."""
    changed = []
    for result in results:
        rows = [log[0] for log in result.get("answers", []) if log]
        # judge() asks the next question only when the first answer was a valid warning.
        warned = [log for log in result.get("answers", []) if len(log) > 1]
        changed.append({**result, "found": [{"line": None}] * len(warned) if rows else []})
    return changed


def score(labels: str, outputs: list[str], rules: str) -> None:
    """One table for all outputs. Cuts with the label "unsure" or without a label do not count."""

    def load(path: str) -> dict:
        return json.loads(Path(path).read_text(encoding="utf-8"))

    answers, known = load(labels)["answers"], {"changed": True, "same": False}
    words = {
        r["id"]: r["found"] or r.get("leftovers") for r in (load(rules)["results"] if rules else [])
    }
    print(
        "| Model | Caught | False warnings | Errors | Seconds | Missed |\n|---|---|---|---|---|---|"
    )
    for output in outputs:
        saved = load(output)
        results = [
            {
                **r,
                "changed": known.get(answers.get(r["id"])),
                "found": r["found"] or ([{"line": None}] if words.get(r["id"]) else []),
            }
            for r in saved["results"]
        ]
        s = summary(results)
        name = saved["model"] + (" + word checks" if rules else "")
        print(
            f"| {name} | {s['caught']} of {s['harmful']} | {s['false_warnings']} of {s['harmless']} "
            f"| {s['errors']} | {s['seconds_each']} | {', '.join(s['missed'])} |"
        )


def main() -> None:
    arguments = sys.argv[1:]
    if arguments[0] == "score":
        rules = ""
        if "--rules" in arguments:
            at = arguments.index("--rules")
            rules = arguments[at + 1]
            del arguments[at : at + 2]
        score(arguments[1], arguments[2:], rules)
        return
    options = {"--pause": "0", "--mode": "confirm", "--second": "", "--first": ""}
    for name in options:
        if name in arguments:
            at = arguments.index(name)
            options[name] = arguments[at + 1]
            del arguments[at : at + 2]
    think = "--think" in arguments
    if think:
        arguments.remove("--think")
    way = options["--mode"]
    if way not in meaning.MODES:
        raise SystemExit(f"Choose one of {', '.join(meaning.MODES)}.")
    os.environ["MEANING_SECOND_MODEL"] = options["--second"]
    cases = json.loads(Path(arguments[0]).read_text(encoding="utf-8"))
    output = Path(arguments[1])
    model, name = None, "rules"
    if arguments[2] != "rules":
        key = os.getenv("MEANING_API_KEY", "").strip()
        model = Service(arguments[2], key, arguments[3], think)
        name = f"{model.model} {way}{' think' if think else ''}"
        name += f" + {options['--second']}" if options["--second"] else ""
    older = {}
    if options["--first"]:
        saved = json.loads(Path(options["--first"]).read_text(encoding="utf-8"))
        older = {r["id"]: r for r in saved["results"] if "error" not in r}
        for case in cases:
            if case["id"] in older and older[case["id"]]["lines"] != case["lines"]:
                raise SystemExit(f"{options['--first']} was made with other cuts.")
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
        if not first:
            time.sleep(float(options["--pause"]))
        first = False
        started, result = time.monotonic(), dict(case)
        try:
            result |= run(case, model, way, older.get(case["id"]))
        except LLMError as exc:
            result |= {"error": str(exc), "found": []}
        result["seconds"] = round(time.monotonic() - started, 1)
        results[case["id"]] = result
        right = bool(result["found"]) == case.get("changed")
        mark = "ERROR" if "error" in result else "RIGHT" if right else "WRONG"
        if "error" not in result and case.get("changed") is None:
            mark = "WARNING" if result["found"] else "-"
        print(case["id"], mark, result.get("error", ""), f"{result['seconds']} s", flush=True)
        ordered = [results[c["id"]] for c in cases if c["id"] in results]
        data = {"model": name, "summary": summary(ordered), "results": ordered}
        output.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    ordered = [results[case["id"]] for case in cases]
    print(name, json.dumps(summary(ordered), indent=1))
    if way == "confirm" and model:
        only_one = summary(first_question_only(ordered))
        del only_one["caught_with_the_right_line"], only_one["seconds_each"]
        print('The same model with --mode "one":', json.dumps(only_one, indent=1))


if __name__ == "__main__":
    main()
