"""Make short test videos in every color look from one of your projects.

    python scripts/color_test.py review_69 --project "part of the name" --start 60 --seconds 12

It makes the same seconds without color, in all six looks, and one vertical video with Cinema, captions
and zooms. looks.jpg shows three moments in every look. colors.json says what was wrong with each
camera, how strong the look is there, and how the color of the skin changed in the finished video. Your
project does not change. --find "a word" starts there. --list shows your projects.
"""

import argparse
import json
import math
import os
import shutil
import sys
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import color, video_clipper, vision, zoom  # noqa: E402
from core.projects import Store  # noqa: E402
from core.speaker import read_sound  # noqa: E402
from core.timeline import apply_op, lines_in, new_timeline, part_of  # noqa: E402
from utils.ffmpeg import frame_rate, media_info  # noqa: E402


def frames_of(video: str, seconds: list[float], rate: Fraction) -> list:
    import cv2

    film, found = cv2.VideoCapture(video), []
    for second in seconds:
        film.set(cv2.CAP_PROP_POS_FRAMES, round(second * rate))
        good, picture = film.read()
        if good:
            high, wide = picture.shape[:2]
            part = 800 / max(high, wide)
            picture = cv2.resize(picture, (round(wide * part), round(high * part)))
        found.append(picture if good else None)
    film.release()
    return found


def skin_of(picture, face) -> tuple | None:
    """(lightness, hue, strength) of the skin of this face."""
    skin = color.measure(picture, [face])["skin"]
    return color._skin_color(color.lab_of(skin.reshape(-1, 3))) if skin.any() else None


def skin_changes(plain: str, made: str, seconds: float, rate: Fraction) -> dict:
    """The biggest and the usual change of the skin between two videos with the same pictures."""
    moments = [0.4 + n for n in range(max(1, int(seconds - 0.4)))]
    light, hue, strength = [], [], []
    pairs = zip(frames_of(plain, moments, rate), frames_of(made, moments, rate), strict=True)
    for before, after in pairs:
        if before is None or after is None:
            continue
        for face in vision._faces(before)[:1]:
            old, new = skin_of(before, face), skin_of(after, face)
            if old and new:
                light.append(abs(new[0] - old[0]))
                hue.append(abs((new[1] - old[1] + 180) % 360 - 180))
                strength.append(new[2] / max(old[2], 0.01))
    if not light:
        return {"faces": 0}
    middle = len(light) // 2
    return {
        "faces": len(light),
        "hue_usual": round(sorted(hue)[middle], 1),
        "hue_most": round(max(hue), 1),
        "light_usual": round(sorted(light)[middle], 3),
        "light_most": round(max(light), 3),
        "strength_usual": round(sorted(strength)[middle], 2),
    }


def flicker(made: str, plain: str, seconds: float, rate: Fraction) -> float:
    """How much the light of the color itself changes from one picture to the next, from 0 to 255.

    The difference between both videos must stand still while the camera stays. Cuts do not count.
    """
    import cv2
    import numpy

    first, second, before, steps = cv2.VideoCapture(plain), cv2.VideoCapture(made), None, []
    for _ in range(round(seconds * rate)):
        good, one = first.read()
        fine, two = second.read()
        if not (good and fine):
            break
        small = [
            cv2.resize(x, (32, 18), interpolation=cv2.INTER_AREA).astype(float) for x in (one, two)
        ]
        change = small[1] - small[0]
        if before is not None and numpy.abs(small[0] - before[0]).mean() < 4:
            steps.append(abs(float((change - before[1]).mean())))
        before = small[0], change
    first.release()
    second.release()
    return round(max(steps, default=0.0), 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", nargs="?")
    parser.add_argument("--project", default="")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--seconds", type=float, default=12.0)
    parser.add_argument("--find", default="", help="start 2 seconds before this word")
    parser.add_argument("--list", action="store_true")
    options = parser.parse_args()
    store, usable = Store(Path(os.getenv("RELENT_DATA_DIR") or "data") / "relent.db"), []
    for row in store.projects():
        project = store.project(row["id"])
        path = project.get("video_path") or ""
        lines = (project.get("result") or {}).get("segments", [])
        if lines and os.path.isfile(path):
            usable.append((project["name"], path, lines))
    if options.list or not options.folder:
        for name, path, _ in usable:
            size = media_info(path)
            print(f"{name}  |  {size['seconds']:.0f} s, {size['width']}x{size['height']}")
        return
    wanted = options.find.lower()
    chosen = [
        item
        for item in usable
        if options.project.lower() in item[0].lower()
        and any(wanted in line["text"].lower() for line in item[2])
    ]
    if not chosen:
        raise SystemExit("No project with this name, a video and a transcript. Try --list.")
    name, path, lines = chosen[0]
    start = options.start
    if wanted:
        place = next(line for line in lines if wanted in line["text"].lower())
        start = max(0.0, place["start"] - 2)
    folder = Path(options.folder)
    folder.mkdir(parents=True, exist_ok=True)
    print("project:", name)

    rate, info = frame_rate(path), media_info(path)
    whole = new_timeline(rate, info["seconds"])
    part = part_of(whole, round(start * rate), round(options.seconds * rate))
    began, looks = time.monotonic(), {}
    vision.look_at_pieces(path, part, looks)
    print(f"reading the pictures: {time.monotonic() - began:.1f} s")
    began = time.monotonic()
    studied = color.study(part, looks)
    report = {"project": name, "start": start, "video": info}
    report["seconds_to_study"] = round(time.monotonic() - began, 2)
    report["cameras"] = [{"frames": one["spans"], "wrong": one["fix"]["why"]} for one in studied]
    for one in report["cameras"]:
        print("   camera", one["frames"], ", ".join(one["wrong"]) or "good already")

    def make(timeline: dict, target: str, **more) -> float:
        began = time.monotonic()
        made = video_clipper.render_timeline(path, timeline, **more)
        shutil.move(made, folder / target)
        return round(time.monotonic() - began, 1)

    report["plain"] = {"seconds_to_make": make(part, "0_plain.mp4")}
    plain, moments = str(folder / "0_plain.mp4"), [options.seconds * n / 6 for n in (1, 3, 5)]
    rows = [[picture] for picture in frames_of(plain, moments, rate)]
    for number, look in enumerate(color.LOOKS, start=1):
        strength = 100 if look == "clean" else color.STRENGTH
        timeline = apply_op(part, {"type": "color", "look": look, "strength": strength})
        colors, target = color.plan(timeline, studied), f"{number}_{look}.mp4"
        entry = {"seconds_to_make": make(timeline, target, colors=colors)}
        # The strength is the same in every camera. "calm": how much less skin gets. "hold": how much less
        # the lightest, darkest and fullest colors get.
        entry |= {name: [one[name] for one in colors] for name in ("amount", "calm", "hold")}
        made = str(folder / target)
        if look != "mono":
            entry["skin"] = skin_changes(plain, made, options.seconds, rate)
        entry["flicker"] = flicker(made, plain, options.seconds, rate)
        report[look] = entry
        print(f"{target}: {entry}")
        for row, picture in zip(rows, frames_of(made, moments, rate), strict=True):
            row.append(picture)
    write_sheet(rows, folder / "looks.jpg")

    # Everything together: captions and zooms must be exactly the same with and without color.
    said = lines_in(whole, part, lines)
    timeline = {**part, "shape": "vertical", "captions": True, "caption_style": "signature"}
    crops = vision.follow_faces(path, timeline)
    placed = video_clipper.plan_captions(path, timeline, said, crops, looks)
    zooms = zoom.plan(
        timeline,
        said,
        looks,
        video_clipper.Boxes(path, timeline, crops),
        read_sound(path, 0, info["seconds"]),
        "auto",
        "normal",
        "normal",
        video_clipper.caption_boxes(timeline, said, placed),
        [],
    )
    timeline = apply_op(timeline, {"type": "zoom_all", "zooms": zooms})
    before = video_clipper.plan_all(path, timeline, said, crops, looks)
    timeline = apply_op(timeline, {"type": "color", "look": "cinema"})
    after = video_clipper.plan_all(path, timeline, said, crops, looks)
    same = before["words"] == after["words"] and before["moves"] == after["moves"]
    colors = color.plan(timeline, studied)
    took = make(
        timeline,
        "7_vertical_cinema_signature.mp4",
        lines=said,
        crops=crops,
        plan=after,
        colors=colors,
    )
    report["vertical"] = {"seconds_to_make": took, "captions_and_zooms_the_same": same}
    print("vertical with captions and zooms:", report["vertical"])
    text = json.dumps(report, ensure_ascii=False, indent=1)
    (folder / "colors.json").write_text(text, encoding="utf-8")


def write_sheet(rows: list[list], path: Path) -> None:
    import cv2
    import numpy

    names, wide = ["Before", *color.NAMES.values()], 400
    sheet = []
    for row in rows:
        if any(picture is None for picture in row):
            continue
        high = math.ceil(row[0].shape[0] * wide / row[0].shape[1])
        small = [cv2.resize(picture, (wide, high), interpolation=cv2.INTER_AREA) for picture in row]
        for name, picture in zip(names, small, strict=True):
            for thick, ink in ((4, (0, 0, 0)), (1, (255, 255, 255))):
                cv2.putText(picture, name, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, ink, thick)
        sheet.append(numpy.hstack(small))
    if sheet:
        cv2.imencode(".jpg", numpy.vstack(sheet))[1].tofile(str(path))


if __name__ == "__main__":
    main()
