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
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import corrections, wordcheck  # noqa: E402
from core.projects import Store  # noqa: E402


def places_of(lines: list[dict], found: list[dict]) -> list[dict]:
    """The sound around each word, as wordcheck.listen takes it."""
    every = [
        (number, place, *word[:3])
        for number, line in enumerate(lines)
        for place, word in enumerate(line.get("words") or [])
    ]
    places, around = [], wordcheck.AROUND_SECOND
    for one in found:
        index = next((i for i, w in enumerate(every) if w[:2] == (one["line"], one["word"])), None)
        if index is None:
            continue
        start, end = max(0.0, every[index][2] - around), every[index][3] + around
        near = [i for i, word in enumerate(every) if start <= word[2] and word[3] <= end]
        if index in near:
            words = [every[i][4] for i in near]
            place = {"was": one["was"], "start": start, "end": end, "words": words}
            places.append({**place, "at": near.index(index)})
    return places


def hear(path: str, groups: list[list[dict]], about: str) -> tuple[float, list]:
    """(seconds, what the model says about each word)"""
    began, answers = time.monotonic(), []
    for group in groups:
        with tempfile.TemporaryDirectory() as folder:
            sound = str(Path(folder) / "part.wav")
            wordcheck._sound(path, [(place["start"], place["end"]) for place in group], sound)
            again = wordcheck._hear(sound, True)
        words, first = [word for place in group for word in place["words"]], 0
        for place in group:
            answers.append(list(wordcheck.compare(words, first + place["at"], again, about)))
            first += len(place["words"])
    return round(time.monotonic() - began, 1), answers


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
    places = places_of(lines, found)
    report = {"project": name, "words": [place["was"] for place in places]}
    report["seconds_to_load"] = round(wordcheck._load_second(), 1)
    # The first time is always slower. It must not count for one of the two ways.
    report["seconds_first_time"] = hear(path, [places[:1]], name)[0]
    alone, one = hear(path, [[place] for place in places], name)
    groups = wordcheck._together(places, wordcheck.ROOM)
    together, several = hear(path, groups, name)
    report |= {"seconds_one_at_a_time": alone, "seconds_together": together}
    report["times_faster"] = round(alone / max(together, 0.1), 2)
    report["the_same_answer"] = (
        f"{sum(a == b for a, b in zip(one, several, strict=True))} of {len(places)}"
    )
    report["one_at_a_time"], report["together"] = one, several
    folder = Path(options.folder)
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, ensure_ascii=False, indent=1)
    (folder / "second_model.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
