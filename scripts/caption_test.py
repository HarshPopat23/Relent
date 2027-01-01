"""Make short test videos of every caption style from one of your projects.

    python scripts/caption_test.py review_58 --list
    python scripts/caption_test.py review_58 --project "part of the name" --start 60 --seconds 10

It makes a wide and a vertical video of each style and writes captions.json: the time of each render, every word
with its place, and how often a word stands over a face or over text in the picture, for example a
sign. Your project does not change.
"""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import captions, spotlight, video_clipper, vision  # noqa: E402
from core.projects import Store  # noqa: E402
from core.timeline import (  # noqa: E402
    CAPTION_STYLES,
    apply_op,
    lines_in,
    new_timeline,
    output_words,
    part_of,
)
from utils.ffmpeg import frame_rate, media_info  # noqa: E402


def over_faces(words: list[dict], seen: list[dict], width: int, height: int) -> dict:
    """In how many checked pictures a word covers more than 2% of the biggest face."""
    checked, covered, most = 0, 0, 0.0
    for one in seen:
        now = [word for word in words if word["start"] <= one["at"] < word["until"]]
        if not now or not one["faces"]:
            continue
        left, top, right, bottom = one["faces"][0]
        left, right, top, bottom = left * width, right * width, top * height, bottom * height
        part = 0.0
        for word in now:
            wide = min(right, word["x"] + word["width"]) - max(left, word["x"])
            high = min(bottom, word["y"]) - max(top, word["y"] - 0.73 * word["size"])
            part += max(0, wide) * max(0, high) / ((right - left) * (bottom - top))
        checked, covered, most = checked + 1, covered + int(part > 0.02), max(most, float(part))
    return {"pictures": checked, "word_over_face": covered, "most_percent": round(most * 100, 1)}


def over_text(words: list[dict], seen: list[dict], width: int, height: int) -> int:
    """In how many checked pictures a word stands on something that is written there."""
    covered = 0
    for one in seen:
        rows, columns = one["text"].shape
        for word in words:
            if not word["start"] <= one["at"] < word["until"]:
                continue
            top = max(0, int((word["y"] - 0.73 * word["size"]) / height * rows))
            bottom = max(top + 1, int(word["y"] / height * rows) + 1)
            left = max(0, int(word["x"] / width * columns))
            right = max(left + 1, int((word["x"] + word["width"]) / width * columns) + 1)
            if float(one["text"][top:bottom, left:right].mean()) > 0.2 * 255:
                covered += 1
                break
    return covered


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("--project", default="")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--list", action="store_true")
    options = parser.parse_args()
    store = Store(Path(os.getenv("RELENT_DATA_DIR") or "data") / "relent.db")
    usable = []
    for row in store.projects():
        project = store.project(row["id"])
        path = project.get("video_path") or ""
        lines = (project.get("result") or {}).get("segments", [])
        if lines and os.path.isfile(path):
            usable.append((project, path, lines))
    if options.list:
        for project, path, lines in usable:
            size = media_info(path)
            timed = sum(bool(line.get("words")) for line in lines)
            print(
                f"{project['name']}  |  {size['seconds']:.0f} s, {size['width']}x{size['height']}, "
                f"{timed} of {len(lines)} lines have word times"
            )
        return
    chosen = [item for item in usable if options.project.lower() in item[0]["name"].lower()]
    if not chosen:
        raise SystemExit("No project with this name, a video and a transcript. Try --list.")
    project, path, lines = chosen[0]
    folder = Path(options.folder)
    folder.mkdir(parents=True, exist_ok=True)
    print("project:", project["name"])

    rate = frame_rate(path)
    whole = new_timeline(rate, media_info(path)["seconds"])
    part = part_of(whole, round(options.start * rate), round(options.seconds * rate))
    said = lines_in(whole, part, lines)
    if not output_words(part, said):
        raise SystemExit("Nobody speaks there. Choose another --start.")
    report = {"project": project["name"], "start": options.start, "seconds": options.seconds}
    plans = []

    def remembers(place):
        def remember(found, seen, width, height):
            words = place(found, seen, width, height)
            plans.append((words, seen, width, height))
            return words

        return remember

    captions.place, spotlight.place = remembers(captions.place), remembers(spotlight.place)
    for shape, name in (("source", "wide"), ("vertical", "vertical")):
        for style in CAPTION_STYLES:
            timeline = apply_op(
                part, {"type": "set", "captions": True, "shape": shape, "caption_style": style}
            )
            crops = vision.follow_faces(path, timeline) if shape != "source" else None
            began = time.monotonic()
            made = video_clipper.render_timeline(path, timeline, said, crops=crops)
            took = round(time.monotonic() - began, 1)
            target = folder / f"{name}_{style}.mp4"
            shutil.move(made, target)
            entry = {"seconds_to_make": took}
            if style != "clean":
                words, seen, width, height = plans[-1]
                entry |= over_faces(words, seen, width, height)
                entry["word_over_text"] = over_text(words, seen, width, height)
                keys = ("text", "start", "until", "x", "y", "size")
                keys += ("on", "off") if style == "spotlight" else ()
                entry["words"] = [
                    {k: w[k] if k == "text" else round(float(w[k]), 2) for k in keys}
                    | {"dark": bool(w["dark"])}
                    for w in words
                ]
            report[f"{name}_{style}"] = entry
            print(target, {key: value for key, value in entry.items() if key != "words"})
    text = json.dumps(report, ensure_ascii=False, indent=1)
    (folder / "captions.json").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
