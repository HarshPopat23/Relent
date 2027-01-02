"""Measure how fast the second speech model is on this computer, and if it hears the same.

    python scripts/second_model_test.py review_69 --project "part of the name" --words 8

It listens to words of one of your projects twice: one place at a time, and several places together as
the app does it. second_model.json has the seconds and both answers. Nothing is changed, and nothing is
downloaded: use "Listen again better" in the app once before. --list shows your projects.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import corrections, wordcheck  # noqa: E402
from core.projects import Store  # noqa: E402


def one_by_one(path: str, lines: list[dict], found: list[dict], about: str) -> dict:
    """The slow way: 30 seconds of work for every single word."""
    answers = {}
    for place in wordcheck.places_of(lines, found, wordcheck.AROUND_SECOND[-1]):
        answers |= wordcheck.hear_places(path, [place], about, True, lambda *_: None)
    return answers


def as_the_app(path: str, lines: list[dict], found: list[dict], about: str) -> dict:
    """Three places at once, and then the unsure words once more with more sound around them."""
    answers = dict.fromkeys(range(len(found)), ("unsure", None))
    for around in wordcheck.AROUND_SECOND:
        places = wordcheck.places_of(lines, found, around)
        places = [place for place in places if answers[place["number"]][0] == "unsure"]
        answers |= wordcheck.hear_places(path, places, about, True, lambda *_: None)
    return answers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", nargs="?")
    parser.add_argument("--project", default="")
    parser.add_argument("--words", type=int, default=8)
    parser.add_argument("--list", action="store_true")
    options = parser.parse_args()
    store, usable = Store(Path(os.getenv("RELENT_DATA_DIR") or "data") / "relent.db"), []
    for row in store.projects():
        project = store.project(row["id"])
        lines = (project.get("result") or {}).get("segments", [])
        if lines and os.path.isfile(project.get("video_path") or ""):
            usable.append((project["name"], project["video_path"], lines))
    if options.list or not options.folder:
        print("\n".join(name for name, _, _ in usable))
        return
    chosen = [one for one in usable if options.project.lower() in one[0].lower()]
    if not chosen:
        raise SystemExit("No project with this name, a video and a transcript. Try --list.")
    if not wordcheck._have_second_model():
        raise SystemExit(
            'The second model is not here yet. Use "Listen again better" once in the app.'
        )
    name, path, lines = chosen[0]
    found = wordcheck.strange(lines, name)[: options.words]
    # Not enough strange words: usual long ones do for the time.
    usual = [
        {"line": number, "word": place, "was": word}
        for number, line in enumerate(lines)
        for place, word in enumerate(corrections.words_of(line))
        if len(word) > 6
    ]
    missing = options.words - len(found)
    if missing > 0:
        found += usual[:: max(1, len(usual) // missing)][:missing]
    report = {"project": name, "words": [one["was"] for one in found]}
    report["seconds_to_load"] = round(wordcheck._load_second(), 1)
    # The first time is always slower. It must not count for one of the two ways.
    one_by_one(path, lines, found[:1], name)
    began = time.monotonic()
    alone = one_by_one(path, lines, found, name)
    middle = time.monotonic()
    app = as_the_app(path, lines, found, name)
    report["seconds_one_by_one"] = round(middle - began, 1)
    report["seconds_as_the_app"] = round(time.monotonic() - middle, 1)
    report["times_faster"] = round((middle - began) / (time.monotonic() - middle), 2)
    unsure = ("unsure", None)
    report["answers"] = {
        f"{number + 1}. {one['was']}": [list(way.get(number, unsure)) for way in (alone, app)]
        for number, one in enumerate(found)
    }
    for key, way in (("unsure_one_by_one", alone), ("unsure_as_the_app", app)):
        report[key] = sum(way.get(n, unsure)[0] == "unsure" for n in range(len(found)))
    folder = Path(options.folder)
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, ensure_ascii=False, indent=1)
    (folder / "second_model.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
