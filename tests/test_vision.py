"""Shot finding and the pictures given to the model."""

import json
from fractions import Fraction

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


def test_a_jacket_is_no_face_but_a_person_who_turns_away_keeps_it():
    clear, turned = (0.3, 0.1, 0.5, 0.4), (0.32, 0.12, 0.52, 0.41)
    jacket = (0.6, 0.5, 0.9, 0.9)
    found = {number: {"faces": [clear] if number < 30 else []} for number in range(0, 100, 10)}
    vision._confirm(found, {40: [turned, jacket], 90: [turned]}, 10)
    assert found[40]["faces"] == [turned]
    # Four looks later nobody knows whether it is the same person.
    assert found[90]["faces"] == []
    assert found[10]["faces"] == [clear]


def test_big_faces_with_a_low_score_are_unsure(monkeypatch):
    import numpy

    def face(left, top, wide, high, score):
        return numpy.array([left, top, wide, high, *[0.0] * 10, score], dtype=numpy.float32)

    class Finder:
        def detect(self, _):
            return 1, [
                face(10, 10, 30, 40, 0.75),
                face(60, 10, 20, 30, 0.9),
                face(90, 10, 5, 8, 0.72),
            ]

    monkeypatch.setattr(vision, "_finder", lambda *_: Finder())
    picture, unsure = numpy.zeros((100, 100, 3), numpy.uint8), []
    faces = vision._faces(picture, 0.06, unsure)
    assert [face[0] for face in faces] == [60.0, 90.0]
    assert [face[0] for face in unsure] == [10.0]
    assert len(vision._faces(picture)) == 3


def _write(picture, text, place, size, thick, ink):
    import cv2

    cv2.putText(picture, text, place, cv2.FONT_HERSHEY_DUPLEX, size, ink, thick, cv2.LINE_AA)


def test_a_large_thick_title_is_found_but_not_white_things():
    import cv2
    import numpy

    picture = numpy.full((360, 640), 40, "uint8")
    _write(picture, "STARTALK", (90, 200), 2.4, 12, 250)
    (left, top, right, bottom), *_ = vision._thick_titles(picture)
    assert 70 < left < 130 and 430 < right < 600 and 120 < top < 170 and 185 < bottom < 225
    # Five white cups, and a wall of windows with soft borders.
    things = numpy.full((360, 640), 40, "uint8")
    for x in range(5):
        cv2.circle(things, (90 + 100 * x, 180), 30, 250, -1)
    assert vision._thick_titles(things) == []
    assert vision._thick_titles(cv2.GaussianBlur(picture, (31, 31), 0)) == []


def test_the_bar_of_a_name_belongs_to_the_name():
    import cv2
    import numpy

    picture = numpy.random.default_rng(1).integers(0, 90, (360, 640, 3)).astype("uint8")
    picture = cv2.GaussianBlur(picture, (5, 5), 0)
    cv2.rectangle(picture, (40, 290), (240, 325), (30, 160, 230), -1)
    _write(picture, "THIAGO", (70, 316), 0.8, 2, (255, 255, 255))
    bars = vision._tags(picture, [(70, 298, 180, 318)])
    assert bars and min(bar[0] for bar in bars) <= 50 and max(bar[2] for bar in bars) >= 230
    # Without a bar there is only the picture behind the letters.
    plain = numpy.full((360, 640, 3), 60, "uint8")
    _write(plain, "THIAGO", (70, 316), 0.8, 2, (255, 255, 255))
    assert vision._tags(plain, [(70, 298, 180, 318)]) == []


def _room(seed: int):
    """A room without small patterns, as a phone sees a wall: 90 x 160, and bigger than the picture."""
    import cv2
    import numpy

    small = numpy.random.default_rng(seed).integers(30, 220, (4, 6, 3)).astype("uint8")
    return cv2.resize(small, (160, 90), interpolation=cv2.INTER_CUBIC)


def _hand(rooms: list[tuple], seed: int = 0) -> list:
    """Pictures of 32 x 18 as from a phone in a hand. rooms: (picture, how many frames)."""
    import cv2
    import numpy

    film, number = [], 0
    for room, frames in rooms:
        for _ in range(frames):
            left = 40 + 34 * numpy.sin(number / 9 + seed) + 3 * numpy.sin(number / 2.3)
            top = 22 + 16 * numpy.sin(number / 13 + 1)
            part = room[int(top) : int(top) + 45, int(left) : int(left) + 80]
            light = 1 + 0.06 * numpy.sin(number / 20)
            part = cv2.resize(part, (32, 18), interpolation=cv2.INTER_AREA) * light
            film.append(numpy.clip(part, 0, 255).astype("uint8"))
            number += 1
    return film


def test_a_phone_that_moves_is_no_new_camera():
    for seed in range(6):
        film = _hand([(_room(seed), 240)], seed)
        assert vision._camera_cuts(film, Fraction(30)) == []
        assert vision._changes(film, Fraction(30)) == ([], [])


def test_a_real_cut_is_found_while_the_phone_moves():
    for seed in range(6):
        film = _hand([(_room(seed), 120), (_room(seed + 50), 120)], seed)
        places, cameras = vision._changes(film, Fraction(30))
        assert len(cameras) == 1 and abs(cameras[0] - 120) <= 1
        assert len(places) == 1 and abs(places[0] - 120) <= 1


def test_captions_keep_their_places_when_the_camera_stands_still():
    import numpy

    # Somebody light walks through a dark room. For captions this may be a new place.
    film = []
    for number in range(150):
        picture = numpy.full((18, 32, 3), 20, "uint8")
        left = 4 + int(number // 30) * 5
        picture[3:16, left : left + 7] = 200
        film.append(picture)
    edges = vision._shot_edges(film, Fraction(25))[1:]
    assert edges and vision._changes(film, Fraction(25))[0] == edges
