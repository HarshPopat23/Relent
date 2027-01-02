"""Make one video with color, captions and zooms together, and check that they do not disturb each other.

    python scripts/demo_test.py review_70/selfie --project "part of the name" --seconds 20

0_plain.mp4 is the video as it was. 1_captions_zooms.mp4 has captions and zooms. 2_all.mp4 has the same
captions and zooms, and color. demo.mp4 shows the first and the last side by side. demo.json says
whether captions and zooms stayed the same, and if the color jumps while the camera does not change.
--shape is source or vertical. Your project does not change. --list shows your projects.
"""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from caption_test import jumps, over_faces, over_text  # noqa: E402
from color_test import flicker, frames_of, skin_changes  # noqa: E402

from core import color, video_clipper, vision, zoom  # noqa: E402
from core.poster import LOOKS as STYLES  # noqa: E402
from core.projects import Store  # noqa: E402
from core.speaker import read_sound  # noqa: E402
from core.timeline import apply_op, lines_in, new_timeline, part_of  # noqa: E402
from utils.ffmpeg import frame_rate, media_info, run_ffmpeg  # noqa: E402


def make(folder: Path, path: str, lines: list[dict], start: float, seconds: float, **wanted):
    """The videos, and what was measured. wanted: shape, style and look."""
    import cv2
    import numpy

    folder.mkdir(parents=True, exist_ok=True)
    rate, info = frame_rate(path), media_info(path)
    whole = new_timeline(rate, info["seconds"])
    part = part_of(whole, round(start * rate), round(seconds * rate))
    part = apply_op(part, {"type": "set", "shape": wanted["shape"], "captions": False})
    said, looks = lines_in(whole, part, lines), {}
    vision.look_at_pieces(path, part, looks)
    crops = vision.follow_faces(path, part) if wanted["shape"] != "source" else None

    def render(timeline: dict, name: str, **more) -> float:
        began = time.monotonic()
        made = video_clipper.render_timeline(path, timeline, crops=crops, **more)
        shutil.move(made, folder / name)
        return round(time.monotonic() - began, 1)

    seconds_to_make = {"plain": render(part, "0_plain.mp4")}
    timeline = apply_op(part, {"type": "set", "captions": True, "caption_style": wanted["style"]})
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
        vision.speakers(path, timeline, looks) if wanted["shape"] == "source" else [],
    )
    timeline = apply_op(timeline, {"type": "zoom_all", "zooms": zooms})
    seen = []
    usual = vision.seen_in_edit

    def remember(*these, **more):
        seen.append(usual(*these, **more))
        return seen[-1]

    vision.seen_in_edit = remember
    try:
        before = video_clipper.plan_all(path, timeline, said, crops, looks)
    finally:
        vision.seen_in_edit = usual
    name = "1_captions_zooms.mp4"
    seconds_to_make["captions_zooms"] = render(timeline, name, lines=said, plan=before)
    look = {"type": "color", "look": wanted["look"]}
    colored = apply_op(timeline, look)
    after = video_clipper.plan_all(path, colored, said, crops, looks)
    studied = color.study(colored, looks)
    colors = color.plan(colored, studied)
    seconds_to_make["all"] = render(colored, "2_all.mp4", lines=said, plan=after, colors=colors)

    width, height = after["size"]
    words, made = after["words"], str(folder / "2_all.mp4")
    cuts = {one["camera"] for one in looks.values() if one["camera"] >= 0}
    report = {
        **wanted,
        "size": [width, height],
        "cameras": [{"frames": one["spans"], "wrong": one["fix"]["why"]} for one in studied],
        "camera_cuts": sorted(round(float(cut / rate), 2) for cut in cuts),
        "words": len([word for word in words if word["text"]]),
        "zooms": len(zooms),
        "captions_the_same": before["words"] == after["words"],
        "zooms_the_same": before["moves"] == after["moves"],
        # Above 2 you can see it: the color jumps while the camera stays.
        "color_jump": flicker(made, str(folder / name), seconds, rate),
        "skin": skin_changes(str(folder / name), made, seconds, rate),
        **over_faces(words, seen[0], width, height),
        "word_over_text": over_text(words, seen[0], width, height),
        **jumps(words, seen[0], width, height),
        "seconds_to_make": seconds_to_make,
    }
    report["good"] = bool(
        report["captions_the_same"] and report["zooms_the_same"] and report["color_jump"] <= 2
    )
    high = min(1280, height) // 2 * 2
    view = f"scale=-2:{high},setsar=1"
    sides = ["-i", str(folder / "0_plain.mp4"), "-i", made, "-filter_complex"]
    sides += [f"[0:v]{view}[a];[1:v]{view}[b];[a][b]hstack[v]", "-map", "[v]", "-map", "1:a?"]
    sides += ["-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p", "-c:a", "copy"]
    run_ffmpeg([*sides, str(folder / "demo.mp4")], "The video side by side could not be made.")
    moments = [seconds * (n + 0.5) / 6 for n in range(6)]
    rows = []
    for file in ("0_plain.mp4", name, "2_all.mp4"):
        pictures = [one for one in frames_of(str(folder / file), moments, rate) if one is not None]
        pictures = [cv2.resize(one, (300, 300 * height // width)) for one in pictures]
        rows.append(numpy.hstack(pictures))
    least = min(row.shape[1] for row in rows)
    sheet = numpy.vstack([row[:, :least] for row in rows])
    cv2.imencode(".jpg", sheet)[1].tofile(str(folder / "sheet.jpg"))
    text = json.dumps(report, ensure_ascii=False, indent=1)
    (folder / "demo.json").write_text(text, encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", nargs="?")
    parser.add_argument("--project", default="")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--shape", default="source", choices=["source", "vertical"])
    parser.add_argument("--style", default="signature", choices=sorted(STYLES))
    parser.add_argument("--look", default="warm", choices=list(color.LOOKS))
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
    name, path, lines = chosen[0]
    print("project:", name)
    seconds = min(options.seconds, media_info(path)["seconds"] - options.start)
    wanted = {"shape": options.shape, "style": options.style, "look": options.look}
    report = make(Path(options.folder), path, lines, options.start, seconds, **wanted)
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
