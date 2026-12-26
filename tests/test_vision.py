"""Shot finding and the pictures given to the model."""

import json

import pytest

import core.vision as vision


def test_shots_cover_the_whole_video():
    assert vision.shots([], 10) == [(0.0, 10.0)]
    assert vision.shots([0.4, 4.0, 4.3, 9.8], 10) == [(0.0, 4.0), (4.0, 10)]
    for changes, length in ([], 7200.0), ([i * 1.5 for i in range(1, 400)], 601.0):
        found = vision.shots(changes, length)
        assert 0 < len(found) <= vision.MAX_FRAMES
        assert found[0][0] == 0 and found[-1][1] == length
        assert all(a[1] == b[0] for a, b in zip(found, found[1:], strict=False))


def test_crop_uses_the_middle_face():
    seen = [
        {"start": 0, "end": 5, "face_x": 0.2},
        {"start": 5, "end": 9, "face_x": 0.3},
        {"start": 9, "end": 12, "face_x": None},
        {"start": 12, "end": 20, "face_x": 0.9},
    ]
    assert vision.crop_for(0, 9, seen) == 0.3
    assert vision.crop_for(9, 12, seen) == 0.5


def test_look_reads_real_frames(monkeypatch, tmp_path):
    from utils.ffmpeg import run_ffmpeg

    video = tmp_path / "v.mp4"
    colors = [f"color=c={name}:s=320x240:r=25:d=3" for name in ("red", "white", "blue")]
    inputs = [part for color in colors for part in ("-f", "lavfi", "-i", color)]
    run_ffmpeg([*inputs, "-filter_complex", "concat=n=3", "-pix_fmt", "yuv420p", str(video)], "x")
    images = []

    def chat(system, user, *, image, **options):
        images.append(image)
        return json.dumps({"description": "A color", "screen_text": "", "shot": "other"})

    monkeypatch.setattr(vision, "chat", chat)
    steps = []
    seen = vision.look(str(video), 9.0, lambda stage, progress: steps.append(progress))
    assert [entry["description"] for entry in seen] == ["A color"] * 3
    assert all(image.startswith(b"\xff\xd8") for image in images) and steps == sorted(steps)
    assert all(entry["face_x"] is None for entry in seen)


def test_the_crop_moves_exactly_when_the_shot_changes(monkeypatch, tmp_path):
    """Red then blue. The marks at the crop's place show which crop each frame got."""
    from fractions import Fraction

    import cv2

    from core.timeline import apply_op, new_timeline
    from core.video_clipper import render_timeline
    from utils.ffmpeg import run_ffmpeg

    video = tmp_path / "v.mp4"
    red = "color=c=red:s=640x360:r=25:d=4,drawbox=x=100:y=0:w=20:h=360:c=white:t=fill"
    blue = "color=c=blue:s=640x360:r=25:d=4,drawbox=x=500:y=0:w=20:h=360:c=white:t=fill"
    inputs = ["-f", "lavfi", "-i", red, "-f", "lavfi", "-i", blue]
    run_ffmpeg([*inputs, "-filter_complex", "concat=n=2", "-pix_fmt", "yuv420p", str(video)], "x")

    def people(picture):
        center = 110 / 640 if picture[..., 2].mean() > picture[..., 0].mean() else 510 / 640
        return [(center - 0.05, center + 0.05)]

    monkeypatch.setattr(vision, "_people", people)
    monkeypatch.setenv("VIDEO_ENCODER", "cpu")

    timeline = apply_op(new_timeline(Fraction(25), 8), {"type": "trim", "clip": 1, "in": 50})
    timeline = apply_op(timeline, {"type": "set", "shape": "vertical"})
    crops = vision.follow_faces(str(video), timeline)
    assert [first for first, _ in crops[0]] == [0, 50]
    frames = cv2.VideoCapture(render_timeline(str(video), timeline, [], crops))
    count = 0
    while (read := frames.read())[0]:
        middle = read[1][900, 540]
        assert middle.min() > 200, f"frame {count} has the wrong crop"
        count += 1
    assert count == 150


def test_slow_fades_and_the_right_person(monkeypatch):
    """A photo that fades into another one is a new shot. A small moving thing is not."""
    from fractions import Fraction

    import numpy

    random = numpy.random.default_rng(1)
    first, second = random.integers(0, 255, (2, 18, 32, 3)).astype(float)
    fade = [first + (second - first) * step / 25 for step in range(25)]
    edges = vision._shot_edges([first] * 50 + fade + [second] * 50, Fraction(25))
    assert len(edges) == 2 and 50 <= edges[1] <= 75
    moving = [first.copy() for _ in range(100)]
    for number, picture in enumerate(moving):
        picture[5:9, number // 5 : number // 5 + 4] = 0
    assert vision._shot_edges(moving, Fraction(25)) == [0]

    # Two people who fit are shown together. Someone small in the background is ignored.
    assert vision._center([(0.4, 0.5), (0.52, 0.6)], 0.32)[0] == pytest.approx(0.5)
    assert vision._center([(0.4, 0.5), (0.55, 0.58)], 0.32)[0] == pytest.approx(0.45)
    assert vision._center([], 0.32) is None
    # A big face seen in a few pictures wins over a small one seen in all of them.
    assert vision._best_place([(0.4, 0.16)] * 3 + [(0.85, 0.05)] * 10, 0.32) == 0.4
