"""Zooms: the edits, what they do in the picture, the choice of places, and the chat."""

import subprocess
import time
from fractions import Fraction

import numpy
import pytest
from starlette.testclient import TestClient

import server
from core import caption_plan, color, video_clipper, vision, zoom, zoom_chat
from core.edit_chat import is_command
from core.timeline import EditError, apply_op, new_timeline
from utils.ffmpeg import ffmpeg_path, media_info


def _timeline(seconds=40.0, *zooms):
    timeline = new_timeline(Fraction(25), seconds)
    for start, end, kind in zooms:
        timeline = apply_op(timeline, {"type": "zoom_add", "in": start, "out": end, "kind": kind})
    return timeline


class _Boxes:
    def __init__(self, box=(0.0, 0.0, 1.0, 1.0), jumps=()):
        self.box, self.jumps = box, list(jumps)

    def __call__(self, number, inside):
        return self.box


# The same colors in every picture.
MEASURED = color.measure(numpy.full((90, 160, 3), 90, "uint8"), [])


def _looks(seconds=40, face=(0.45, 0.2, 0.55, 0.4), cuts=(), text=0, faces=None):
    found = {}
    for number in range(0, int(seconds * 25), 8):
        here = faces(number) if faces else [face] if face else []
        cut = next((c for c in cuts if number - 8 < c <= number), -1)
        found[number] = {
            "faces": here,
            "cut": cut,
            "text": numpy.full((36, 64), text, "uint8"),
            "light": numpy.zeros((36, 64), "uint8"),
            "busy": numpy.zeros((36, 64), "uint8"),
            **MEASURED,
        }
    return found


def _line(text, start=0.0, step=0.4):
    words = [[start + step * n, start + step * n + 0.3, w] for n, w in enumerate(text.split())]
    return {"start": start, "end": words[-1][1], "text": text, "words": words}


# The edits.


def test_add_change_and_delete_a_zoom():
    timeline = _timeline(40, (100, 150, "punch"))
    one = timeline["zooms"][0]
    assert (one["kind"], one["size"]) == ("punch", 1.25)
    changed = apply_op(timeline, {"type": "zoom_edit", "zoom": one["id"], "in": 120, "size": 1.3})
    assert changed["zooms"][0] | {"in": 120, "out": 150, "size": 1.3} == changed["zooms"][0]
    # Another kind has its own usual size.
    pulled = apply_op(changed, {"type": "zoom_edit", "zoom": one["id"], "kind": "push"})
    assert pulled["zooms"][0]["size"] == 1.18
    assert apply_op(changed, {"type": "zoom_remove", "zoom": one["id"]})["zooms"] == []
    assert timeline["zooms"][0]["in"] == 100


def test_two_zooms_are_never_at_the_same_place():
    timeline = _timeline(40, (100, 200, "smooth"))
    with pytest.raises(EditError):
        apply_op(timeline, {"type": "zoom_add", "in": 150, "out": 250})
    # A new one in front gets shorter.
    both = apply_op(timeline, {"type": "zoom_add", "in": 50, "out": 150})
    assert [(z["in"], z["out"]) for z in both["zooms"]] == [(50, 100), (100, 200)]
    with pytest.raises(EditError):
        apply_op(both, {"type": "zoom_edit", "zoom": both["zooms"][0]["id"], "out": 130})


@pytest.mark.parametrize(
    "op",
    [
        {"in": 0, "out": 5},
        {"in": 0, "out": 50, "kind": "spin"},
        {"in": 0, "out": 50, "size": 3},
        {"in": 0, "out": 50, "size": "big"},
        {"in": 900, "out": 2000},
    ],
)
def test_a_wrong_zoom_is_refused(op):
    with pytest.raises(EditError):
        apply_op(_timeline(), {"type": "zoom_add", **op})


def test_a_zoom_stays_with_its_words_after_a_cut():
    timeline = _timeline(40, (500, 560, "punch"))
    cut = apply_op(timeline, {"type": "remove", "in": 100, "out": 300})
    assert cut["zooms"] == timeline["zooms"]
    moves = zoom.moves(cut, _looks(), _Boxes())
    assert [(m["in"], m["out"]) for m in moves] == [(500, 560)]


# What a zoom does.


def test_the_shape_of_each_zoom():
    timeline = _timeline(
        40, (0, 100, "punch"), (100, 200, "smooth"), (200, 300, "push"), (300, 400, "pull")
    )
    punch, smooth, push, pull = zoom.moves(timeline, _looks(), _Boxes())
    # A punch is there after a moment, a smooth zoom takes longer. Both stop softly, and then they
    # still come closer, very slowly.
    ways = [zoom.part_at(punch, n) for n in range(100)]
    assert ways[0] < 0.5 and ways[7] > 0.89 and ways == sorted(ways) and ways[-1] == 1
    ways = [zoom.part_at(smooth, n) for n in range(99, 201)]
    assert ways[0] == 0 and ways[7] < 0.5 and ways[16] > 0.89 and ways[-1] == 0
    assert zoom.part_at(push, 200) == 0 and zoom.part_at(push, 299) == pytest.approx(1)
    assert zoom.part_at(pull, 300) == 1 and zoom.part_at(pull, 399) == pytest.approx(0)


def test_only_another_camera_jumps_back():
    for kind, slow in (("punch", True), ("smooth", True), ("push", True), ("angle", False)):
        (move,) = zoom.moves(_timeline(40, (100, 200, kind)), _looks(), _Boxes())
        assert bool(move["fall"]) == slow
        # Nobody sees a move back when a new camera comes at this moment.
        (move,) = zoom.moves(_timeline(40, (100, 200, kind)), _looks(cuts=(200,)), _Boxes())
        assert move["fall"] == 0


def test_the_picture_goes_to_the_face():
    timeline = _timeline(40, (0, 100, "angle"))
    timeline["zooms"][0]["size"] = 1.5
    for face in ((0.6, 0.15, 0.72, 0.35), (0.25, 0.15, 0.37, 0.35)):
        (move,) = zoom.moves(timeline, _looks(face=face), _Boxes())
        left, _, right, _ = zoom.box_at([move], 99)
        middle = (face[0] + face[2]) / 2
        assert abs((middle - left) / (right - left) - 0.5) < abs(middle - 0.5) * 0.6


NEIL, CHUCK = (0.13, 0.08, 0.21, 0.27), (0.68, 0.08, 0.77, 0.27)
TALKS = [{"in": 0, "out": 325, "who": 0.17}, {"in": 325, "out": 650, "who": 0.725}]


def test_a_zoom_on_one_person_leaves_the_other_one_out():
    looks = _looks(40, faces=lambda _: [NEIL, CHUCK])
    timeline = _timeline(40, (0, 100, "angle"))
    timeline["zooms"][0] |= {"size": 1.6}
    both = zoom.moves(timeline, looks, _Boxes())[0]
    assert both["size"] < 1.5
    for who, face, other in ((0.17, NEIL, CHUCK), (1, CHUCK, NEIL)):
        timeline["zooms"][0]["who"] = who
        (move,) = zoom.moves(timeline, looks, _Boxes())
        assert move["size"] >= 1.6
        left, top, right, bottom = zoom.box_at([move], 99)
        assert left <= face[0] and right >= face[2] and top <= face[1] and bottom >= face[3]
        assert other[0] >= right or other[2] <= left


def test_each_speaker_gets_a_camera():
    looks = _looks(26, faces=lambda _: [NEIL, CHUCK])
    for kind in ("auto", "angle"):
        found = zoom.plan(
            _timeline(26), LINES, looks, _Boxes(), None, kind, "normal", "normal", (), TALKS
        )
        assert {one["who"] for one in found} == {0.17, 0.725}
        turn = next(one["in"] for one in found if one["who"] == 0.725)
        for one in found:
            assert one["kind"] == "angle" and one["size"] >= 1.35
            # No zoom goes on when the other person speaks.
            assert one["out"] <= turn or one["in"] >= turn
        assert apply_op(_timeline(26), {"type": "zoom_all", "zooms": found})["zooms"]
    # Without knowing who speaks, everybody stays in the picture.
    found = zoom.plan(_timeline(26), LINES, looks, _Boxes())
    assert found and not any("who" in one for one in found)


def test_a_new_speaker_starts_with_a_word():
    words = [
        {"start": 1.0, "end": 1.9, "ends": True},
        {"start": 2.4, "end": 3.0, "ends": False},
        {"start": 3.1, "end": 5.0, "ends": True},
    ]
    talks = [{"in": 0, "out": 75, "who": 0.2}, {"in": 75, "out": 200, "who": 0.8}]
    first, second = zoom._turns(talks, words, Fraction(25))
    # The model hears whole seconds. Second 2.4 is where the new sentence starts.
    assert first["out"] == second["in"] == 58
    assert talks[0]["out"] == 75


def test_the_person_of_a_zoom_can_change():
    timeline = _timeline(40, (100, 150, "angle"))
    op = {"type": "zoom_edit", "zoom": timeline["zooms"][0]["id"]}
    left = apply_op(timeline, {**op, "who": 0})
    assert left["zooms"][0]["who"] == 0
    assert apply_op(left, {**op, "size": 1.5})["zooms"][0]["who"] == 0
    assert "who" not in apply_op(left, {**op, "who": None})["zooms"][0]
    for bad in (2, -1, "left", True):
        with pytest.raises(EditError):
            apply_op(timeline, {**op, "who": bad})


def test_the_crop_does_not_jump_when_the_same_person_moves():
    here, there = (0.40, 0.50), (0.44, 0.54)
    biggest = [here] * 8 + [there] * 8 + [(0.7, 0.8)] * 8
    edges = [0, 48, 96]
    # Frame 48 is only a movement. At 96 another face comes, and 48 counts when the camera changed.
    assert vision._real_edges(edges, [], biggest, 6, Fraction(25)) == [0, 96]
    assert vision._real_edges(edges, [48], biggest, 6, Fraction(25)) == edges
    assert vision._real_edges(edges, [], [None] * 24, 6, Fraction(25)) == edges


def test_a_title_stands_still_and_a_shirt_does_not():
    rng = numpy.random.default_rng(2)
    picture = rng.integers(0, 60, (90, 160, 3)).astype("uint8")
    letters = (rng.random((10, 60)) > 0.5)[..., None] * numpy.uint8(200)
    now, before = picture.copy(), picture[::-1].copy()
    now[40:50, 50:110] = before[40:50, 50:110] = letters
    assert vision._stands_still(before, now, (50, 40, 110, 50))
    before[40:50, 50:110] = letters[:, ::-1]
    assert not vision._stands_still(before, now, (50, 40, 110, 50))


def test_a_zoom_ends_before_a_circle_that_grows():
    rng = numpy.random.default_rng(3)
    old, new = (rng.integers(0, 255, (18, 32, 3)).astype("uint8") for _ in range(2))
    film = []
    for number in range(100):
        picture = old.copy() if number < 68 else new.copy()
        if 60 <= number < 68:
            half = number - 59
            picture[9 - half : 9 + half, 16 - 2 * half : 16 + 2 * half] = new[
                9 - half : 9 + half, 16 - 2 * half : 16 + 2 * half
            ]
        film.append(picture)
    (cut,) = vision._camera_cuts(film, Fraction(25))
    assert 58 <= cut <= 63


@pytest.mark.parametrize(
    "face", [(0.0, 0.1, 0.12, 0.35), (0.85, 0.0, 0.99, 0.3), (0.4, 0.6, 0.6, 0.99)]
)
@pytest.mark.parametrize("size", [1.1, 1.3, 1.6])
def test_the_face_stays_in_the_picture(face, size):
    timeline = _timeline(40, (0, 100, "punch"))
    timeline["zooms"][0]["size"] = size
    (move,) = zoom.moves(timeline, _looks(face=face), _Boxes())
    left, top, right, bottom = zoom.box_at([move], 50)
    assert left <= face[0] and top <= face[1] and right >= face[2] and bottom >= face[3]
    assert 0 <= left < right <= 1 and 0 <= top < bottom <= 1


def test_two_people_stay_in_the_picture_or_there_is_no_zoom():
    timeline = _timeline(40, (0, 100, "punch"))
    two = lambda _: [(0.1, 0.2, 0.2, 0.4), (0.75, 0.2, 0.85, 0.4)]  # noqa: E731
    (move,) = zoom.moves(timeline, _looks(faces=two), _Boxes())
    left, _, right, _ = zoom.box_at([move], 50)
    assert left <= 0.1 and right >= 0.85
    wide = lambda _: [(0.0, 0.2, 0.1, 0.4), (0.9, 0.2, 1.0, 0.4)]  # noqa: E731
    assert zoom.moves(timeline, _looks(faces=wide), _Boxes()) == []


def test_a_camera_cut_ends_the_zoom():
    timeline = _timeline(40, (100, 200, "smooth"))
    (move,) = zoom.moves(timeline, _looks(cuts=[170]), _Boxes())
    assert (move["in"], move["out"], move["fall"]) == (100, 170, 0)
    # It began just before the new camera, so it belongs to the new one.
    (move,) = zoom.moves(timeline, _looks(cuts=[110]), _Boxes())
    assert (move["in"], move["out"]) == (110, 200)
    # A vertical video that goes to another person is a cut too.
    (move,) = zoom.moves(timeline, _looks(), _Boxes(jumps=[160]))
    assert move["out"] == 160


def test_a_slow_push_goes_on_after_a_cut_in_the_edit():
    timeline = apply_op(
        _timeline(40, (100, 300, "push")), {"type": "remove", "in": 180, "out": 220}
    )
    first, second = zoom.moves(timeline, _looks(), _Boxes())
    assert (first["begin"], first["finish"], second["begin"], second["finish"]) == (0, 0.5, 0.5, 1)


def test_the_zoom_of_a_vertical_video_uses_the_crop():
    box = (0.5, 0.0, 0.8, 1.0)
    (move,) = zoom.moves(
        _timeline(40, (0, 100, "punch")), _looks(face=(0.6, 0.2, 0.7, 0.4)), _Boxes(box)
    )
    assert move["x"] == pytest.approx(0.5, abs=0.01)


# The picture.


@pytest.fixture(scope="module")
def dot_video(tmp_path_factory):
    """A white dot on grey, at x 400 and y 120 of 640 x 360, for four seconds."""
    path = tmp_path_factory.mktemp("zoom") / "dot.mp4"
    dot = "geq=lum='if(lt(hypot(X-400,Y-120),9),235,60)':cb=128:cr=128"
    command = [
        ffmpeg_path(),
        "-v",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=gray:s=640x360:r=25:d=4",
    ]
    command += ["-f", "lavfi", "-i", "sine=d=4", "-vf", f"format=yuv420p,{dot}"]
    subprocess.run([*command, "-c:v", "libx264", "-crf", "8", "-shortest", str(path)], check=True)
    return str(path)


def _dots(path, wide, high):
    raw = ["-f", "rawvideo", "-pix_fmt", "gray", "-"]
    data = subprocess.run(
        [ffmpeg_path(), "-v", "error", "-i", path, *raw], capture_output=True
    ).stdout
    pictures = numpy.frombuffer(data, "uint8").reshape(-1, high, wide).astype(float)
    found = []
    for picture in pictures:
        light = numpy.clip(picture - 110, 0, None)
        ys, xs = numpy.mgrid[0:high, 0:wide]
        found.append(((light * xs).sum() / light.sum(), (light * ys).sum() / light.sum()))
    return found


def test_the_finished_video_zooms_like_the_plan(dot_video, monkeypatch):
    monkeypatch.setenv("VIDEO_ENCODER", "cpu")
    timeline = new_timeline(Fraction(25), 4)
    for start, end, kind in ((5, 25, "punch"), (30, 60, "smooth"), (62, 90, "push")):
        timeline = apply_op(timeline, {"type": "zoom_add", "in": start, "out": end, "kind": kind})
    # A split in the middle of a zoom must not be seen.
    timeline = apply_op(timeline, {"type": "split", "clip": 1, "at": 45})
    moves = zoom.moves(timeline, _looks(4, face=(0.3, 0.2, 0.4, 0.4)), _Boxes())
    plan = {"words": [], "size": (640, 360), "moves": moves}
    made = video_clipper.render_timeline(dot_video, timeline, [], plan=plan)
    dots = _dots(made, 640, 360)
    assert len(dots) == 100
    for number, (x, y) in enumerate(dots):
        left, top, right, bottom = zoom.box_at(moves, number) or (0, 0, 1, 1)
        want = (400 / 640 - left) / (right - left) * 640, (120 / 360 - top) / (bottom - top) * 360
        assert (x, y) == pytest.approx(want, abs=0.8), number


def test_very_many_zooms_go_through_a_file(dot_video, monkeypatch):
    monkeypatch.setenv("VIDEO_ENCODER", "cpu")
    monkeypatch.setattr(video_clipper, "LONGEST_FILTER", 50)
    timeline = apply_op(new_timeline(Fraction(25), 4), {"type": "zoom_add", "in": 5, "out": 25})
    moves = zoom.moves(timeline, _looks(4), _Boxes())
    plan = {"words": [], "size": (640, 360), "moves": moves}
    made = video_clipper.render_timeline(dot_video, timeline, [], plan=plan)
    assert media_info(made)["seconds"] == pytest.approx(4, abs=0.1)


def _share(box, face):
    wide = min(box[2], face[2]) - max(box[0], face[0])
    return max(0, wide) * max(0, min(box[3], face[3]) - max(box[1], face[1]))


@pytest.mark.parametrize(
    "box",
    [
        (0.3, 0.48, 0.7, 0.56),
        (0.62, 0.2, 0.95, 0.3),
        (0.05, 0.2, 0.38, 0.3),
        (0.35, 0.02, 0.65, 0.08),
    ],
)
@pytest.mark.parametrize("size", [1.18, 1.34, 1.5])
def test_a_zoom_never_pushes_a_face_under_a_caption(box, size):
    """The word is just below, right of, left of or above the face, with very little room."""
    timeline = _timeline(40, (0, 100, "punch"))
    timeline["zooms"][0]["size"] = size
    face = (0.42, 0.2, 0.58, 0.45)
    word = {"start": 0.0, "until": 4.0, "box": box, "dark": False}
    for move in zoom.moves(timeline, _looks(face=face), _Boxes(), [word]):
        left, top, right, bottom = zoom.box_at([move], 50)
        now = [
            (face[i] - (left, top)[i % 2]) / ((right - left), (bottom - top))[i % 2]
            for i in range(4)
        ]
        area = (box[2] - box[0]) * (box[3] - box[1])
        assert _share(box, now) <= (_share(box, face) / area + 0.03) * area


def test_a_word_that_is_not_there_now_does_not_matter():
    timeline = _timeline(40, (0, 100, "punch"))
    later = {"start": 20.0, "until": 24.0, "box": (0.3, 0.4, 0.7, 0.5), "dark": False}
    (move,) = zoom.moves(timeline, _looks(), _Boxes(), [later])
    assert move["size"] == 1.25


@pytest.mark.parametrize("style", ["big_small", "spotlight"])
def test_zooms_never_change_captions(dot_video, monkeypatch, style):
    def see(_path, _timeline, looks=None, _report=None):
        looks = {} if looks is None else looks
        looks.update(_looks(4))
        return looks

    monkeypatch.setattr(vision, "look_at_pieces", see)
    lines = [_line("This costs 400 million dollars and nobody knows.", 0.2)]
    change = {"type": "set", "captions": True, "caption_style": style}
    plain = apply_op(new_timeline(Fraction(25), 4), change)
    zoomed = apply_op(
        plain, {"type": "zoom_add", "in": 10, "out": 90, "kind": "punch", "size": 1.5}
    )
    before = video_clipper.plan_all(dot_video, plain, lines)
    after = video_clipper.plan_all(dot_video, zoomed, lines)
    assert after["words"] == before["words"] and len(before["words"]) == 8
    assert before["moves"] == []


def test_a_zoom_does_not_shift_picture_or_sound(tmp_path, monkeypatch):
    """A flash and a beep at the same moments stay together, to the frame, in and after a zoom."""
    monkeypatch.setenv("VIDEO_ENCODER", "cpu")
    path = tmp_path / "flash.mp4"
    light = "geq=lum='if(lt(mod(N,25),3),235,40)':cb=128:cr=128"
    beep = "aevalsrc='if(lt(mod(t,1),0.12),0.5*sin(6000*t),0)':s=48000:d=6"
    command = [
        ffmpeg_path(),
        "-v",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=gray:s=320x180:r=25:d=6",
    ]
    command += ["-f", "lavfi", "-i", beep, "-vf", f"format=yuv420p,{light}", "-c:v", "libx264"]
    subprocess.run([*command, "-c:a", "aac", str(path)], check=True)
    timeline = _timeline(6, (20, 60, "punch"), (70, 130, "smooth"))
    moves = zoom.moves(timeline, _looks(6), _Boxes())
    plan = {"words": [], "size": (320, 180), "moves": moves}
    made = video_clipper.render_timeline(str(path), timeline, [], plan=plan)
    raw = ["-f", "rawvideo", "-pix_fmt", "gray", "-"]
    data = subprocess.run(
        [ffmpeg_path(), "-v", "error", "-i", made, *raw], capture_output=True
    ).stdout
    light = numpy.frombuffer(data, "uint8").reshape(-1, 180 * 320).mean(axis=1)
    assert len(light) == 150
    flashes = [n for n in range(1, 150) if light[n] > 140 >= light[n - 1]]
    assert flashes == [25, 50, 75, 100, 125]
    raw = ["-ac", "1", "-ar", "16000", "-f", "s16le", "-"]
    data = subprocess.run(
        [ffmpeg_path(), "-v", "error", "-i", made, *raw], capture_output=True
    ).stdout
    loud = numpy.abs(numpy.frombuffer(data, "<i2").astype(float))
    for frame in flashes:
        around = loud[int(frame / 25 * 16000) - 3200 : int(frame / 25 * 16000) + 3200]
        assert int((around > 3000).argmax()) - 3200 == pytest.approx(0, abs=640)


def test_without_a_zoom_nothing_is_different():
    timeline = _timeline(4)
    assert video_clipper.find_moves("missing.mp4", timeline) == []
    assert video_clipper._crop("source", [(0, 0.5)]) == ""
    steps = [(0, 0.5), (40, 0.7)]
    boxes = video_clipper._seen_boxes({**timeline, "shape": "vertical"}, [steps], 1920, 1080)
    assert [len(entry) for entry in boxes[0]] == [2, 2]
    assert not caption_plan.needed(timeline)
    assert caption_plan.needed(_timeline(4, (0, 50, "punch")))


# A vertical video follows a face that leaves the crop.


def test_the_crop_only_moves_when_the_face_leaves():
    rate, width = Fraction(25), 0.3
    still = [(n, 0.45, 0.55) for n in range(0, 200, 6)]
    assert vision._stay_inside(still, 0, 200, 0.5, width, rate) == [(0, 0.5)]
    walk = still[:20] + [
        (n, 0.45 + (n - 114) * 0.01, 0.55 + (n - 114) * 0.01) for n in range(120, 138, 6)
    ]
    walk += [(n, 0.67, 0.77) for n in range(138, 200, 6)]
    steps = vision._stay_inside(walk, 0, 200, 0.5, width, rate)
    assert steps[0] == (0, pytest.approx(0.5, abs=0.02)) and len(steps) > 1
    for frame, left, right in walk:
        center = zoom.center_at(steps, frame)
        assert center - width / 2 <= left + 0.03 and right - 0.03 <= center + width / 2


def test_another_person_does_not_move_the_crop():
    rate = Fraction(25)
    faces = [(n, 0.45, 0.55) if n % 24 else (n, 0.05, 0.15) for n in range(6, 200, 6)]
    assert vision._stay_inside(faces, 0, 200, 0.5, 0.3, rate) == [(0, 0.5)]


def test_the_crop_of_the_video_slides(dot_video, monkeypatch):
    monkeypatch.setenv("VIDEO_ENCODER", "cpu")
    timeline = {**new_timeline(Fraction(25), 4), "shape": "square"}
    steps = [(0, 0.6), (40, 0.5, 20)]
    made = video_clipper.render_timeline(dot_video, timeline, [], crops=[steps])
    dots = _dots(made, 1080, 1080)
    for number in (10, 39, 50, 80):
        center = zoom.center_at(steps, number)
        assert dots[number][0] == pytest.approx((400 - center * 640 + 180) * 3, abs=4)


# The choice of places.

LINES = [
    _line("And then he told me that this is the most important decision.", 0),
    _line("So we went there and we looked at it for a while and talked.", 5),
    _line("It costs 400 million dollars every single year.", 11),
    _line("Nobody in the company wanted to believe the numbers at first.", 15),
    _line("That is the reason why I left.", 21),
]


@pytest.mark.parametrize("kind", ["auto", "punch", "smooth", "push", "angle", "pull"])
@pytest.mark.parametrize("often", ["few", "many"])
def test_chosen_zooms_follow_the_rules(kind, often):
    timeline = _timeline(26)
    found = zoom.plan(
        timeline, LINES, _looks(26, cuts=[375]), _Boxes(), None, kind, "strong", often
    )
    assert found
    for one, after in zip(found, [*found[1:], None], strict=True):
        least, most = zoom.LENGTHS[one["kind"]]
        # A little longer is better than an end in the middle of a sentence.
        assert least - 0.05 <= (one["out"] - one["in"]) / 25 <= 1.8 * most + 0.6
        # Never over a camera cut.
        assert one["out"] <= 375 or one["in"] >= 375
        assert after is None or after["in"] >= one["out"]
    apply_op(timeline, {"type": "zoom_all", "zooms": found})


def test_many_has_more_zooms_than_few_and_strong_is_bigger():
    def sizes(strength, often):
        found = zoom.plan(
            _timeline(26), LINES, _looks(26), _Boxes(), None, "punch", strength, often
        )
        return [one["size"] for one in found]

    assert len(sizes("normal", "many")) > len(sizes("normal", "few"))
    assert max(sizes("soft", "normal")) < min(sizes("strong", "normal"))


def test_an_important_word_gets_the_zoom():
    found = zoom.plan(_timeline(26), LINES, _looks(26), _Boxes(), None, "punch", "normal", "few")
    words = [
        word["text"].strip(".")
        for word in zoom.heard_words(_timeline(26), LINES)
        if any(one["in"] <= word["start"] * 25 + 2 < one["in"] + 12 for one in found)
    ]
    assert {"400", "important"} & set(words)


def test_no_zoom_without_a_face_or_on_a_new_title():
    assert zoom.plan(_timeline(26), LINES, _looks(26, face=None), _Boxes()) == []
    looks = _looks(26)
    for number, look in looks.items():
        if number > 325:
            look["text"] = numpy.full((36, 64), 120, "uint8")
    found = zoom.plan(_timeline(26), LINES, looks, _Boxes(), None, "auto", "normal", "many")
    assert found and all(one["out"] <= 345 for one in found)


@pytest.mark.parametrize("kind", ["auto", "punch", "smooth", "angle"])
@pytest.mark.parametrize("often", ["few", "normal", "many"])
def test_there_are_about_as_many_zooms_as_asked(kind, often):
    found = zoom.plan(_timeline(26), LINES, _looks(26), _Boxes(), None, kind, "normal", often)
    wanted = 26 / zoom.OFTEN[often][0]
    assert 0.6 * wanted <= len(found) <= wanted + 1


def test_no_zoom_ends_in_the_middle_of_a_sentence():
    lines = [_line("I was scared of it, and so I told my dad about the thing. It was hard.", 0)]
    words = {word[2]: word for word in lines[0]["words"]}
    lines[0]["words"] = [
        # A rest after "told": people stop to think, and that is no end.
        [a + (0.4 if a > words["told"][0] else 0), b + (0.4 if a > words["told"][0] else 0), w]
        for a, b, w in lines[0]["words"]
    ]
    timeline = _timeline(8)
    for kind in ("punch", "smooth", "push", "angle"):
        found = zoom.plan(timeline, lines, _looks(8), _Boxes(), None, kind, "normal", "many")
        heard = zoom.heard_words(timeline, lines)
        assert found
        for one in found:
            last = [word["text"] for word in heard if word["start"] * 25 < one["out"] - 2][-1]
            assert last in ("it,", "thing.", "hard.")


def test_a_movement_is_no_cut_but_a_new_camera_and_a_slow_fade_are():
    rng = numpy.random.default_rng(1)
    rooms = [rng.integers(0, 90, (18, 32, 3)).astype("uint8") for _ in range(3)]
    film = []
    for number in range(150):
        room = 0 if number < 60 else 1 if number < 110 else 2
        picture = rooms[room].astype(float)
        if 104 <= number < 116:
            # Twelve pictures of a slow fade.
            part = (number - 103) / 13
            picture = rooms[1] * (1 - part) + rooms[2] * part
        # Somebody light walks through the dark room.
        left = 4 + abs((number % 40) - 20)
        picture = picture.copy()
        picture[6:14, left : left + 5] = 160
        film.append(picture.astype("uint8"))
    flash = [picture.copy() for picture in film]
    flash[30] = numpy.full((18, 32, 3), 250, "uint8")
    for pictures in (film, flash):
        cuts = vision._camera_cuts(pictures, Fraction(25))
        assert len(cuts) == 2
        assert cuts[0] == 60
        assert abs(cuts[1] - 110) <= 4


TITLE = (0.3, 0.84, 0.6, 0.88)


def _with_title(seconds, start, end, line=TITLE, **more):
    looks = _looks(seconds, **more)
    for number, look in looks.items():
        there = start <= number < end
        look["lines"] = [line] if there else []
        look["busy"] = look["busy"].copy()
        if there:
            look["busy"][29:33, 18:40] = 120
    return looks


def test_a_title_stays_in_the_picture():
    timeline = _timeline(12, (100, 200, "smooth"))
    timeline["zooms"][0]["size"] = 1.5
    free = zoom.moves(timeline, _looks(12), _Boxes())[0]
    looks = _with_title(12, 120, 230)
    move = zoom.moves(timeline, looks, _Boxes())[0]
    assert move["size"] < free["size"]
    left, top, right, bottom = zoom.box_at([move], 150)
    assert left <= TITLE[0] and right >= TITLE[2] and top <= 0.2 and bottom >= TITLE[3] + 0.01
    # A sign that is there all the time is part of the room.
    move = zoom.moves(timeline, _with_title(12, 0, 300), _Boxes())[0]
    assert move["size"] == free["size"]


def test_a_cup_that_looks_like_letters_is_no_title():
    looks = _with_title(12, 0, 300)
    for number, look in looks.items():
        # The finder of text sees it only sometimes, but the picture is the same.
        look["lines"] = look["lines"] if 120 <= number < 200 else []
    assert zoom._titles(looks, set(), sorted(looks)) == []


def test_a_person_far_away_gets_a_bigger_zoom():
    face = (0.66, 0.12, 0.69, 0.17)
    looks = _looks(26, face=None)
    for number, look in looks.items():
        # She turns away again and again.
        look["far"] = [face] if number % 24 == 0 else []
    found = zoom.plan(_timeline(26), LINES, looks, _Boxes(), None, "smooth", "normal", "normal")
    assert len(found) >= 3
    assert {one["size"] for one in found} == {1.43}
    timeline = apply_op(_timeline(26), {"type": "zoom_all", "zooms": found})
    move = zoom.moves(timeline, looks, _Boxes())[0]
    left, top, right, bottom = zoom.box_at([move], (move["in"] + move["out"]) // 2)
    # She is in the picture with her arms, and closer to the middle than before.
    assert left < 0.62 and right > 0.73 and top < 0.1 and bottom > 0.32
    middle = (0.675 - left) / (right - left)
    assert abs(middle - 0.5) < 0.675 - 0.5
    # A crowd is not one person.
    for look in looks.values():
        look["far"] = [(x, 0.5, x + 0.03, 0.55) for x in (0.1, 0.3, 0.5, 0.7)]
    assert zoom.plan(_timeline(26), LINES, looks, _Boxes()) == []


def test_one_moment_at_the_end_does_not_make_the_whole_zoom_small():
    def faces(number):
        # He bows at the end of the shot.
        return [(0.4, 0.2, 0.6, 0.5)] if number < 190 else [(0.4, 0.6, 0.6, 0.9)]

    timeline = _timeline(10, (100, 200, "smooth"))
    timeline["zooms"][0]["size"] = 1.3
    move = zoom.moves(timeline, _looks(10, faces=faces), _Boxes())[0]
    assert move["size"] == pytest.approx(1.3, abs=0.01)
    assert 166 <= move["out"] < 200 and move["fall"]


def test_what_the_pictures_show_is_saved_completely(tmp_path):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"x")
    looks = _with_title(4, 20, 60)
    for number, look in looks.items():
        look["far"] = [(0.1, 0.2, 0.3, 0.4)] * (number % 3)
        look["camera"] = 40 if number == 40 else -1
        look |= color.measure(numpy.full((90, 160, 3), number % 200, numpy.uint8), [])
    caption_plan.write_looks(tmp_path, str(video), "25/1", looks)
    again = caption_plan.read_looks(tmp_path, str(video), "25/1")
    assert sorted(again) == sorted(looks)
    for number, look in looks.items():
        for name in ("faces", "far", "lines", "cut", "camera"):
            assert again[number][name] == look[name]
        assert (again[number]["busy"] == look["busy"]).all()


def test_a_silent_piece_is_no_problem():
    timeline = apply_op(
        _timeline(40),
        {"type": "keep_only", "parts": [{"in": 700, "out": 900}, {"in": 0, "out": 120}]},
    )
    assert all(one["out"] <= 120 for one in zoom.plan(timeline, LINES, _looks(40), _Boxes()))


def test_an_edit_without_words_has_no_zoom():
    assert zoom.plan(_timeline(26), [], _looks(26), _Boxes()) == []


# The chat.


def _ask(request, timeline):
    about, other = zoom_chat.split_request(request, is_command)
    chosen = [{"in": 10, "out": 60, "kind": "punch", "size": 1.18}]
    calls = []
    edits, reply = zoom_chat.plan_zooms(
        about, timeline, LINES, lambda *asked: calls.append(asked) or chosen
    )
    for edit in edits:
        timeline = apply_op(timeline, edit["op"])
    return timeline.get("zooms", []), reply, other, calls


@pytest.mark.parametrize(
    "request_",
    ["zoom when he says important", 'zoom on "important"', "punch in on the word important"],
)
def test_zoom_on_a_word(request_):
    (one,), _, _, _ = _ask(request_, _timeline(26))
    assert one["in"] <= 3.6 * 25 + 25 * 0.4 * 2 and one["kind"] == "punch"
    assert one["in"] / 25 == pytest.approx(3.96, abs=0.5)


def test_a_word_that_is_not_said_gives_no_zoom():
    zooms, reply, _, _ = _ask("zoom when he says banana", _timeline(26))
    assert zooms == [] and "banana" in reply


def test_remove_and_change_one_zoom():
    timeline = _timeline(26, (10, 60, "punch"), (100, 160, "smooth"), (300, 360, "push"))
    ids = [one["id"] for one in timeline["zooms"]]
    left = {
        "remove the second zoom": [0, 2],
        "delete zoom 3": [0, 1],
        "remove the last zoom": [0, 1],
        "remove the zoom at 0:04": [0, 2],
        "remove all zooms": [],
        "no zoom": [],
    }
    for request, kept in left.items():
        assert [one["id"] for one in _ask(request, timeline)[0]] == [ids[n] for n in kept], request
    assert _ask("make the second zoom stronger", timeline)[0][1]["size"] == 1.38
    assert _ask("change the first zoom to slow push", timeline)[0][0]["kind"] == "push"
    assert all(one["size"] < 1.25 for one in _ask("make all zooms softer", timeline)[0])
    assert "3 zooms" in _ask("remove the ninth zoom", timeline)[1]


def test_zoom_at_a_time_and_by_itself():
    (one,), *_ = _ask("slow zoom at 12 seconds", _timeline(26))
    assert (one["in"], one["kind"]) == (300, "push")
    (one,), *_ = _ask("pull back zoom at the start", _timeline(26))
    assert (one["in"], one["kind"]) == (0, "pull")
    assert _ask("add zooms", _timeline(26))[3] == [("auto", "normal")]
    assert _ask("add many punch zooms", _timeline(26))[3] == [("punch", "many")]


def test_zoom_and_another_command_together():
    zooms, _, other, _ = _ask("cut the intro and zoom when he says reason", _timeline(26))
    assert len(zooms) == 1 and other == "cut the intro"
    assert not zoom_chat.wanted("cut the part about the zoom call")
    assert not zoom_chat.wanted("remove pauses")


# The app.


def test_zooms_in_the_app(dot_video, tmp_path, monkeypatch):
    monkeypatch.setenv("VIDEO_ENCODER", "cpu")

    def see(_path, _timeline, looks=None, _report=None):
        looks = {} if looks is None else looks
        looks.update(_looks(4))
        return looks

    monkeypatch.setattr(vision, "look_at_pieces", see)
    app = server.create_app(data_dir=tmp_path / "data", vector_dir=tmp_path / "vector_db")
    lines = [_line("This costs 400 million dollars and nobody knows.", 0.2)]
    result = {"title": "Zoom", "transcript": "", "segments": lines, "clips": []}
    timeline = new_timeline(Fraction(25), 4)
    url = f"/api/projects/{app.state.store.create_project('Zoom', dot_video, result, timeline)}"
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:

        def finish(answer):
            assert answer.status_code == 202, answer.text
            for _ in range(900):
                job = client.get(f"/api/jobs/{answer.json()['job_id']}").json()
                if job["status"] in {"done", "failed"}:
                    assert job["status"] == "done", job
                    return job["result"]
                time.sleep(0.05)
            raise AssertionError("The job did not end.")

        for bad in ({"kind": "spin"}, {"strength": "huge"}, {"often": "always"}):
            assert client.post(f"{url}/zoom-auto", json=bad).status_code == 422
        found = finish(client.post(f"{url}/zoom-auto", json={"kind": "punch", "often": "many"}))
        assert found["zooms"]
        # It only looks. The page sends the zooms as one edit, so one Undo takes them back.
        assert "zooms" not in client.get(url).json()["timeline"]
        op = {"type": "zoom_all", "zooms": found["zooms"]}
        state = client.post(f"{url}/edits", json={"revision": 0, "op": op}).json()
        assert state["undo_label"] == "Zooms"
        assert len(state["timeline"]["zooms"]) == len(found["zooms"])

        finish(client.post(f"{url}/caption-plan"))
        plan = client.post(f"{url}/caption-plan").json()["plan"]
        assert plan["words"] == [] and plan["moves"][0]["size"] == 1.25
        made = finish(client.post(f"{url}/render", json={"anyway": True}))
        assert client.get(made["reel_url"]).status_code == 200

        finish(client.post(f"{url}/edit-request", json={"request": "remove all zooms"}))
        proposal = client.get(url).json()["proposal"]
        assert proposal["changes"][0]["op"] == {"type": "zoom_all", "zooms": []}
        state = client.post(f"{url}/proposal/apply", json={"id": proposal["id"]}).json()
        assert state["timeline"]["zooms"] == []
        assert client.post(f"{url}/undo").json()["timeline"]["zooms"]
