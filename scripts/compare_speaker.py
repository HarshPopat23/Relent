"""Make the same vertical video twice: with the biggest face, and with the person who speaks.

python scripts/compare_speaker.py VIDEO START_SECOND SECONDS OUTPUT_FOLDER

Saves NAME_before.mp4 and NAME_after.mp4 and prints where the crop moves. The project is not changed.
"""

import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import saliency, vision
from core.timeline import apply_op, new_timeline
from core.video_clipper import render_timeline
from utils.ffmpeg import frame_rate, media_info


def main() -> None:
    video, start, seconds, folder = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    rate = frame_rate(video)
    timeline = new_timeline(rate, media_info(video)["seconds"])
    piece = {"in": round(start * rate), "out": round((start + seconds) * rate)}
    timeline = apply_op(timeline, {"type": "trim", "clip": 1, **piece})
    timeline = apply_op(timeline, {"type": "set", "shape": "vertical"})
    Path(folder).mkdir(parents=True, exist_ok=True)
    follow, place = vision._follow_speaker, saliency.best_place
    shots = []

    def counted(*args):
        found = follow(*args)
        shots.append(found)
        return found

    for name in ("before", "after"):
        old = name == "before"
        vision._follow_speaker = (lambda *args: None) if old else counted
        saliency.best_place = (lambda *args: 0.5) if old else place
        started = time.monotonic()
        crops = vision.follow_faces(video, timeline)
        took = time.monotonic() - started
        result = Path(folder) / f"{Path(video).stem[:30]}_{int(start)}_{name}.mp4"
        shutil.copy(render_timeline(video, timeline, [], crops), result)
        moves = [(round(float(frame / rate), 1), center) for frame, center in crops[0]]
        print(f"{name}: {took:.0f} s to find the places -> {result}\n  (second, place): {moves}")
    sure = sum(found is not None for found in shots)
    print(f"Shots with several people: {len(shots)}, speaker found in {sure}")


if __name__ == "__main__":
    main()
