"""Make short test videos with zooms from one of your projects.

    python scripts/zoom_test.py review_62 --project "part of the name" --start 60 --seconds 30

It makes the automatic zooms (wide, and vertical with Spotlight captions), all strong camera angles,
and many soft zooms. zooms.json says what each zoom does, which words are said in it, and in how many
checked pictures a face touches the edge while the picture is zoomed. Your project does not change.
--list shows your projects.
"""

import argparse
import json
import os
import shutil
import sys
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import video_clipper, vision, zoom  # noqa: E402
from core.projects import Store  # noqa: E402
from core.speaker import read_sound  # noqa: E402
from core.timeline import apply_op, lines_in, new_timeline, part_of  # noqa: E402
from utils.ffmpeg import frame_rate, media_info  # noqa: E402

# name: shape, kind, strength, how often, captions
VIDEOS = {
    "wide_auto": ("source", "auto", "normal", "normal", None),
    "vertical_auto_spotlight": ("vertical", "auto", "normal", "normal", "spotlight"),
    "wide_angles_strong": ("source", "angle", "strong", "normal", None),
    "vertical_many_soft": ("vertical", "auto", "soft", "many", None),
}


def face_at_edge(video: str, moves: list[dict], timeline: dict) -> tuple[int, int]:
    """(pictures with a face over the edge, checked pictures), four a second, only in zooms."""
    import cv2

    rate, position, frames = Fraction(timeline["rate"]), 0, []
    for clip in timeline["clips"]:
        for move in moves:
            start, end = max(move["in"], clip["in"]), min(move["out"], clip["out"])
            step = max(1, round(rate / 4))
            frames += [position + n - clip["in"] for n in range(start + 1, end, step)]
        position += clip["out"] - clip["in"]
    film, touched, checked = cv2.VideoCapture(video), 0, 0
    for frame in sorted(frames):
        film.set(cv2.CAP_PROP_POS_FRAMES, frame)
        good, picture = film.read()
        if not good:
            continue
        high, wide = picture.shape[:2]
        part = 800 / max(high, wide)
        small = cv2.resize(picture, (round(wide * part), round(high * part)))
        faces = vision._faces(small)
        if faces:
            left, top, right, bottom = faces[0]
            checked += 1
            over = left < 0 or top < 0 or right > small.shape[1] or bottom > small.shape[0]
            touched += int(over)
    film.release()
    return touched, checked


def titles_cut(moves: list[dict], looks: dict, timeline: dict) -> int:
    """Pictures where a zoom pushes a title or a name out of the picture. Only for wide videos."""
    near, rate = sorted(looks), Fraction(timeline["rate"])
    found = set()
    for start, end, title in zoom._titles(looks, zoom._cameras(looks), near):
        # At both ends the title is still half there.
        for frame in range(start + round(rate / 4), end - round(rate / 4), 3):
            box = zoom.box_at(moves, frame)
            if box and (
                title[0] < box[0] - 0.002
                or title[1] < box[1] - 0.002
                or title[2] > box[2] + 0.002
                or title[3] > box[3] + 0.002
            ):
                found.add(frame)
    return len(found)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("--project", default="")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--list", action="store_true")
    options = parser.parse_args()
    store = Store(Path(os.getenv("RELENT_DATA_DIR") or "data") / "relent.db")
    usable = []
    for row in store.projects():
        project = store.project(row["id"])
        path = project.get("video_path") or ""
        lines = (project.get("result") or {}).get("segments", [])
        if lines and os.path.isfile(path):
            usable.append((project["name"], path, lines))
    if options.list:
        for name, path, _ in usable:
            size = media_info(path)
            print(f"{name}  |  {size['seconds']:.0f} s, {size['width']}x{size['height']}")
        return
    chosen = [item for item in usable if options.project.lower() in item[0].lower()]
    if not chosen:
        raise SystemExit("No project with this name, a video and a transcript. Try --list.")
    name, path, lines = chosen[0]
    folder = Path(options.folder)
    folder.mkdir(parents=True, exist_ok=True)
    print("project:", name)

    rate = frame_rate(path)
    whole = new_timeline(rate, media_info(path)["seconds"])
    part = part_of(whole, round(options.start * rate), round(options.seconds * rate))
    said, looks, report = lines_in(whole, part, lines), {}, {"project": name}
    began = time.monotonic()
    vision.look_at_pieces(path, part, looks)
    print(f"reading the pictures: {time.monotonic() - began:.1f} s")
    sound = read_sound(path, 0, media_info(path)["seconds"])
    for video, (shape, kind, strength, often, style) in VIDEOS.items():
        timeline = {**part, "shape": shape}
        crops = vision.follow_faces(path, timeline) if shape != "source" else None
        boxes = video_clipper.Boxes(path, timeline, crops)
        styled = {**timeline, "captions": bool(style), "caption_style": style or "clean"}
        placed = video_clipper.plan_captions(path, styled, said, crops, looks) if style else None
        captions = video_clipper.caption_boxes(styled, said, placed)
        talks = vision.speakers(path, timeline, looks) if shape == "source" else []
        zooms = zoom.plan(
            timeline, said, looks, boxes, sound, kind, strength, often, captions, talks
        )
        if not zooms:
            print(video, "no good place for a zoom")
            continue
        timeline = apply_op(timeline, {"type": "zoom_all", "zooms": zooms})
        if style:
            change = {"type": "set", "captions": True, "caption_style": style}
            timeline = apply_op(timeline, change)
        began = time.monotonic()
        plan = video_clipper.plan_all(path, timeline, said, crops, looks)
        made = video_clipper.render_timeline(path, timeline, said, crops=crops, plan=plan)
        took = round(time.monotonic() - began, 1)
        target = folder / f"{video}.mp4"
        shutil.move(made, target)
        moves = plan["moves"]
        still = video_clipper.plan_all(path, {**timeline, "zooms": []}, said, crops, looks)
        # A zoom must never move a caption or change its time.
        pairs = zip(plan["words"], still["words"], strict=True)
        different = sum(word != other for word, other in pairs)
        touched, checked = face_at_edge(str(target), moves, timeline)
        words, start = zoom.heard_words(timeline, said), part["clips"][0]["in"]
        entries = []
        for one in timeline["zooms"]:
            here = [w["text"] for w in words if one["in"] <= w["start"] * rate + 2 < one["out"]]
            sizes = [move["size"] for move in moves if move["zoom"] == one["id"]]
            entries.append(
                {
                    "kind": one["kind"],
                    "from": round(float((one["in"] - start) / rate), 2),
                    "to": round(float((one["out"] - start) / rate), 2),
                    "asked": one["size"],
                    "who": one.get("who"),
                    "size": sizes,
                    "words": " ".join(here),
                }
            )
        report[video] = {
            "seconds_to_make": took,
            "face_at_edge": touched,
            "pictures": checked,
            "titles_cut": titles_cut(moves, looks, timeline) if shape == "source" else None,
            "asked_for": round(options.seconds / zoom.OFTEN[often][0]),
            "zooms_made": len(zooms),
            "caption_words": len(plan["words"]),
            "caption_words_changed_by_zoom": different,
            "zooms": entries,
        }
        print(f"{target}: {took} s, {len(zooms)} zooms, face at the edge {touched} of {checked}")
        if style:
            print(f"   captions: {different} of {len(plan['words'])} words changed by the zooms")
        for entry in entries:
            print(
                f"   {entry['from']:6.2f} to {entry['to']:6.2f}  {entry['kind']:6}  {entry['words']}"
            )
    text = json.dumps(report, ensure_ascii=False, indent=1)
    (folder / "zooms.json").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
