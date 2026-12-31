"""The caption style "big and small": words, phrases, places, and the finished picture."""

import subprocess
import time
from fractions import Fraction

import numpy
import pytest
from starlette.testclient import TestClient

import server
from core import captions, video_clipper, vision
from core.timeline import (
    EditError,
    apply_op,
    lines_in,
    new_timeline,
    output_captions,
    output_words,
    part_of,
    total_frames,
)

TALK = "If you let people have their phones out, the IQ of your employees is lower."


def _line(text, start=0.0, step=0.3):
    words = [
        [start + step * number, start + step * number + 0.25, word]
        for number, word in enumerate(text.split())
    ]
    return {"start": start, "end": words[-1][1], "text": text, "words": words}


def _timeline(seconds=12.0, **settings):
    timeline = new_timeline(Fraction(25), seconds)
    return apply_op(timeline, {"type": "set", "captions": True, **settings})


def _seen(face, seconds=12, light=20):
    return [
        {
            "at": n / 3,
            "faces": [face] if face else [],
            "light": numpy.full((32, 32), light, "uint8"),
            "busy": numpy.zeros((32, 32), "uint8"),
            "text": numpy.zeros((32, 32), "uint8"),
            "new": None,
        }
        for n in range(int(seconds * 3))
    ]


def _boxes(placed):
    """Left, top, right, bottom of the ink of every word."""
    for word in placed:
        width, top, bottom = captions._shape(word["text"], word["size"])
        some = top < 10**5
        yield (
            word["x"],
            word["y"] + top[some].min(),
            word["x"] + width,
            word["y"] + bottom[some].max(),
        )


def test_words_move_with_the_edit():
    line = _line(TALK)
    timeline = _timeline()
    before = output_words(timeline, [line])
    assert [word["text"] for word in before] == TALK.split()
    # Cut "people have" (0.9 to 1.5 s): both words go, and the next ones come 0.6 s earlier.
    timeline = apply_op(timeline, {"type": "remove", "in": 22, "out": 37})
    after = output_words(timeline, [line])
    assert [word["text"] for word in after] == "If you let their phones".split() + TALK.split()[7:]
    assert after[3]["start"] == pytest.approx(before[5]["start"] - 0.6, abs=0.02)
    # Both caption styles say the same words.
    said = output_captions(timeline, [line])[0]["text"]
    assert said.lower() == " ".join(word["text"] for word in after).lower()


def test_words_without_saved_times_are_estimated():
    line = {"start": 1.0, "end": 3.0, "text": "one two three"}
    words = output_words(_timeline(), [line])
    assert [word["text"] for word in words] == ["one", "two", "three"]
    assert words[0]["start"] == pytest.approx(1.0)
    assert words[-1]["end"] == pytest.approx(3.0, abs=0.05)


def test_phrases_keep_every_word_and_the_order():
    line = _line(TALK)
    found = captions.phrases(output_words(_timeline(), [line]))
    words = [word["text"] for phrase in found for word in phrase["words"]]
    assert (
        " ".join(words)
        == "if you let people have their phones out the IQ of your employees is lower"
    )
    for phrase, after in zip(found, found[1:], strict=False):
        assert phrase["end"] <= after["start"] + 1e-6
    for phrase in found:
        assert 1 <= len(phrase["words"]) <= captions.MAX_WORDS
        assert captions._plain(phrase["words"][-1]["text"]) not in {"the", "of", "your", "if"}


def test_names_numbers_and_question_marks_stay():
    lines = [_line("The CEO of Google paid $1.5 million, right? I'm sure India did.")]
    words = [word["text"] for word in captions.tidy(output_words(_timeline(), lines))]
    assert words == "the CEO of Google paid $1.5 million right? I\u2019m sure India did".split()


def test_one_line_is_never_mixed_with_the_next():
    lines = [_line("That is it."), _line("Now we go on.", start=1.0)]
    found = captions.phrases(output_words(_timeline(), lines))
    for phrase in found:
        assert len({word["line"] for word in phrase["words"]}) == 1


@pytest.mark.parametrize(
    "size,face",
    [
        ((1080, 1920), (0.36, 0.24, 0.64, 0.42)),
        ((1080, 1920), (0.28, 0.13, 0.66, 0.42)),
        ((1920, 1080), (0.55, 0.2, 0.67, 0.48)),
        ((1920, 1080), (0.44, 0.15, 0.56, 0.45)),
        ((1080, 1080), (0.38, 0.2, 0.62, 0.5)),
        ((720, 1280), (0.36, 0.24, 0.64, 0.42)),
    ],
)
def test_the_face_stays_free_and_words_stay_in_the_picture(size, face):
    width, height = size
    found = captions.phrases(output_words(_timeline(), [_line(TALK), _line(TALK, start=6.0)]))
    placed = captions.place(found, _seen(face), width, height)
    assert len(placed) == 2 * len(TALK.split())
    left, top, right, bottom = (
        face[0] * width,
        face[1] * height,
        face[2] * width,
        face[3] * height,
    )
    for x0, y0, x1, y1 in _boxes(placed):
        assert x0 >= 0 and y0 >= 0 and x1 <= width and y1 <= height
        assert x1 <= left or x0 >= right or y1 <= top or y0 >= bottom
    # Some words are above the chin and some are below it, in two clearly different sizes.
    assert {word["y"] < bottom for word in placed} == {True, False}
    sizes = [word["size"] for word in placed]
    assert max(sizes) >= 1.5 * min(sizes)


def test_words_of_a_phrase_do_not_cover_each_other():
    for text in (TALK, "Because you are literally lowering the quality of my happy yoga day"):
        found = captions.phrases(output_words(_timeline(), [_line(text)]))
        for phrase in found:
            placed = captions.place([phrase], _seen((0.36, 0.24, 0.64, 0.42)), 1080, 1920)
            total = numpy.zeros((1920, 1080), int)
            for word in placed:
                _, top, bottom = captions._shape(word["text"], word["size"])
                for column, (high, low) in enumerate(zip(top, bottom, strict=True)):
                    if high < low:
                        x = min(1079, round(word["x"]) + column)
                        total[round(word["y"] + high) : round(word["y"] + low), x] += 1
            assert total.max() == 1, " ".join(word["text"] for word in placed)


def test_without_a_face_all_words_stand_below():
    found = captions.phrases(output_words(_timeline(), [_line(TALK)]))
    placed = captions.place(found, _seen(None), 1080, 1920)
    assert min(box[1] for box in _boxes(placed)) > 0.5 * 1920


def test_a_very_long_word_still_fits():
    found = captions.phrases(
        output_words(_timeline(), [_line("Electroencephalographically speaking.")])
    )
    for box in _boxes(captions.place(found, _seen(None), 1080, 1920)):
        assert 0 <= box[0] and box[2] <= 1080


def _changes(seen, at, **new):
    """The same pictures, but another camera from this second on."""
    first = True
    for one in seen:
        if one["at"] >= at:
            one.update(new, new=at if first else None)
            first = False
    return seen


def test_words_that_were_read_leave_before_the_next_camera():
    seen = _changes(_seen((0.36, 0.24, 0.64, 0.42), 4), 2.2)
    found = [{"words": captions.tidy([{"start": 0.2, "end": 0.9, "text": "Hello", "line": 0}])}]
    found[0] |= {"start": 0.2, "end": 2.5}
    placed = captions.place(found, seen, 1080, 1920)
    assert [word["until"] for word in placed] == [pytest.approx(2.19)]


@pytest.mark.parametrize("at", [0.5, 1.0, 1.7, 2.0, 2.3, 2.5])
def test_no_word_keeps_its_place_on_a_face_of_the_next_camera(at):
    """At every moment after the change, also when the phrase ends very soon."""
    left, right = (0.1, 0.2, 0.4, 0.8), (0.6, 0.2, 0.9, 0.8)
    seen = _changes(_seen(left, 4), at, faces=[right])
    line = _line("called Trust the Man right now", 0.1, 0.35)
    found = [{"words": captions.tidy(output_words(_timeline(), [line])), "start": 0.1, "end": 2.6}]
    placed = captions.place(found, seen, 1920, 1080)
    assert {word["text"] for word in placed} == {word["text"] for word in found[0]["words"]}
    for word, (x0, y0, x1, y1) in zip(placed, _boxes(placed), strict=True):
        assert word["until"] < at or word["start"] >= at - 0.011
        face = left if word["until"] < at else right
        assert x1 < face[0] * 1920 or x0 > face[2] * 1920 or y1 < 216 or y0 > 864


def test_words_get_a_new_place_when_the_camera_changes():
    left, right = (0.1, 0.2, 0.4, 0.8), (0.6, 0.2, 0.9, 0.8)
    seen = _changes(_seen(left, 4), 1.0, faces=[right])
    line = _line("called Trust the Man right now", 0.1, 0.35)
    found = [{"words": captions.tidy(output_words(_timeline(), [line])), "start": 0.1, "end": 2.6}]
    placed = captions.place(found, seen, 1920, 1080)
    before = [word for word in placed if word["until"] <= 1.0]
    after = [word for word in placed if word["until"] > 1.0]
    assert len(before) == 3 and len(after) == 6
    for words, face in ((before, left), (after, right)):
        for x0, y0, x1, y1 in _boxes(words):
            assert x1 < face[0] * 1920 or x0 > face[2] * 1920 or y1 < 216 or y0 > 864
    # A word that was there already does not come in again.
    assert [word["still"] for word in after] == [True] * 3 + [False] * 3
    assert all(word["start"] >= 0.98 for word in after)


def test_words_stay_where_they_are_when_the_new_place_is_as_good():
    seen = _changes(_seen((0.36, 0.24, 0.64, 0.42), 4), 1.0)
    line = _line("called Trust the Man right now", 0.1, 0.35)
    found = [{"words": captions.tidy(output_words(_timeline(), [line])), "start": 0.1, "end": 2.6}]
    placed = captions.place(found, seen, 1080, 1920)
    spots = {}
    for word in placed:
        spots.setdefault(word["text"], set()).add((word["x"], word["y"], word["size"]))
    assert all(len(places) == 1 for places in spots.values())


@pytest.mark.parametrize(
    "text, together",
    [
        ("what is Daniel Radcliffe up to these days", ["up to these days", "Daniel Radcliffe"]),
        ("I shot a movie over the summer called Trust the Man", ["over the summer"]),
        ("and we talked with Barack Obama about it", ["Barack Obama"]),
    ],
)
def test_phrases_end_at_a_good_place(text, together):
    words = output_words(_timeline(), [_line(text, step=0.36)])
    parts = [" ".join(w["text"] for w in one["words"]) for one in captions.phrases(words)]
    assert " ".join(parts) == text
    for group in together:
        assert any(group in part for part in parts), parts


def test_rows_that_follow_each_other_start_at_the_same_place():
    line = _line("I shot a movie over the summer")
    words = captions.phrases(output_words(_timeline(), [line]))[0]["words"]
    for turn in (0, 1):
        block = captions._block(words, 95, 189, 400, turn)
        big = max(word["size"] for word in block["words"])
        rows = {}
        for word in block["words"]:
            if word["size"] < big:
                rows.setdefault(word["y"], []).append(word["x"])
        starts = [min(row) for row in rows.values()]
        assert len(starts) > 1 and max(starts) - min(starts) < 1


def test_words_that_look_like_commands_are_only_text(tmp_path):
    placed = captions.place(
        captions.phrases([{"start": 0, "end": 1, "text": r"{\fs900}\Nhi", "line": 0}]),
        [],
        1920,
        1080,
    )
    path = tmp_path / "a.ass"
    assert captions.write(placed, 0, 2, 1920, 1080, str(path))
    text = path.read_text(encoding="utf-8").split("[Events]")[1]
    assert "\\fs900" not in text and "\\N" not in text


# A fast speaker. The second of each word is from a real talk.
FAST = [
    (0.0, "which"), (0.16, "means"), (0.4, "I"), (0.56, "had"), (0.64, "to"), (0.8, "write"),
    (1.04, "a"), (1.12, "lot"), (1.28, "of"), (1.44, "papers."), (2.42, "Now"), (2.72, "when"),
    (2.88, "a"), (2.96, "normal"), (3.2, "student"), (3.44, "writes"), (3.68, "a"),
    (3.76, "paper,"), (4.0, "they"), (4.08, "might"), (4.24, "spread"), (4.48, "the"),
    (4.64, "work"), (4.8, "out"), (5.0, "a"), (5.05, "little"), (5.28, "like"), (5.36, "this."),
]  # fmt: skip


def _fast():
    ends = [at for at, _ in FAST[1:]] + [5.75]
    words = [[at, min(end, at + 0.4), word] for (at, word), end in zip(FAST, ends, strict=True)]
    return {"start": 0.0, "end": 5.75, "text": " ".join(w[2] for w in words), "words": words}


@pytest.mark.parametrize("size", [(1920, 1080), (1080, 1920)])
def test_the_big_word_can_be_read_also_when_someone_talks_fast(size):
    found = captions.phrases(output_words(_timeline(), [_fast()]))
    placed = captions.place(found, _seen((0.4, 0.2, 0.55, 0.45)), *size)
    assert len(placed) == len(FAST)
    for phrase in found:
        words = [word for word in placed if word["until"] == phrase["end"]]
        assert phrase["end"] - phrase["start"] >= 0.78
        lowest = max(word["y"] for word in words)
        big = max(words, key=lambda word: (word["size"], word["y"] == lowest))
        assert big["until"] - big["start"] >= 0.55, big["text"]
        assert captions._plain(big["text"]) not in captions.SMALL_WORDS
    # Words stay close to the sound, and in the same order.
    for at, word in zip(
        [at for at, _ in FAST], sorted(placed, key=lambda w: w["start"]), strict=True
    ):
        assert abs(word["start"] - at) <= 0.3, word["text"]


def test_no_small_word_stands_alone_above():
    for text in ("to hang with you", "from laughing at the stuff", "it's I laugh myself sick"):
        found = captions.phrases(output_words(_timeline(), [_line(text)]))
        assert 1 not in captions._upper_words(found[0]["words"]), text


def test_get_waits_for_its_verb():
    line = _line("when you come on the pod or even when I just get to hang with you", step=0.17)
    found = captions.phrases(output_words(_timeline(), [line]))
    assert all(phrase["words"][-1]["text"] != "get" for phrase in found)


def test_a_stack_has_one_straight_side():
    words = captions.tidy(
        [
            {"start": n, "end": n + 1, "text": t, "line": 0}
            for n, t in enumerate("it's I laugh".split())
        ]
    )
    for side in ("left", "right"):
        block = captions._block(words, 90, 180, 900, 0, "stack", side)
        rows = {}
        for word in block["words"]:
            rows.setdefault(word["y"], []).append(word)
        # "I" is never alone in a row.
        assert [[word["text"] for word in row] for row in rows.values()] == [
            ["it\u2019s"],
            ["I", "laugh"],
        ]
        edges = [
            min(w["x"] for w in row) if side == "left" else max(w["x"] + w["width"] for w in row)
            for row in rows.values()
        ]
        assert max(edges) - min(edges) < 1


def _picture_with(busy, light, faces=(), seconds=4, text=None):
    return [
        {
            "at": n / 3,
            "faces": list(faces),
            "light": light.astype("uint8"),
            "busy": busy.astype("uint8"),
            "text": (busy * 0 if text is None else text).astype("uint8"),
            "new": None,
        }
        for n in range(seconds * 3)
    ]


def test_words_do_not_cover_a_chart():
    busy, light = numpy.zeros((32, 32)), numpy.full((32, 32), 250)
    busy[20:30, 3:30] = 120
    found = captions.phrases(output_words(_timeline(), [_line("so you know the answer")]))
    placed = captions.place(found, _picture_with(busy, light), 1280, 720)
    assert max(box[3] for box in _boxes(placed)) <= 20 / 32 * 720
    # White letters cannot be read on a white slide.
    assert all(word["dark"] for word in placed)


def test_words_do_not_cover_a_sign_in_the_hands():
    """A person is in the picture, and a sheet with text under the face."""
    nothing, light = numpy.zeros((32, 32)), numpy.full((32, 32), 240)
    text = nothing.copy()
    text[17:26, 4:18] = 255
    seen = _picture_with(nothing, light, [(0.45, 0.2, 0.6, 0.45)], text=text)
    found = captions.phrases(output_words(_timeline(), [_line("I shot a movie over the summer")]))
    for word, box in zip(
        placed := captions.place(found, seen, 1920, 1080), _boxes(placed), strict=True
    ):
        inside = (
            box[0] < 18 * 60 and box[2] > 4 * 60 and box[1] < 26 * 33.75 and box[3] > 17 * 33.75
        )
        assert not inside, word["text"]
        # The wall is white, so the letters are dark and need no shadow.
        assert word["dark"]


def test_white_words_on_a_dark_jacket():
    nothing, light = numpy.zeros((32, 32)), numpy.full((32, 32), 240)
    light[16:] = 30
    seen = _picture_with(nothing, light, [(0.05, 0.1, 0.95, 0.5)])
    found = captions.phrases(output_words(_timeline(), [_line("Thank you for asking")]))
    placed = captions.place(found, seen, 1080, 1920)
    assert not any(word["dark"] for word in placed)
    assert min(box[1] for box in _boxes(placed)) >= 0.5 * 1920


@pytest.mark.parametrize("angle", [0, 13])
def test_text_in_the_picture_is_found(angle):
    import cv2
    from PIL import Image, ImageDraw

    drawn = Image.new("L", (640, 360), 235)
    for row in range(4):
        spot = (180, 110 + 32 * row)
        ImageDraw.Draw(drawn).text(spot, "what is he up to", 60, captions._font(20))
    picture = numpy.array(drawn)
    turn = cv2.getRotationMatrix2D((320, 180), angle, 1)
    picture = cv2.warpAffine(picture, turn, (640, 360), borderValue=235)
    found = numpy.zeros((360, 640), bool)
    for left, top, right, bottom in vision._text(picture):
        found[top:bottom, left:right] = True
    ink = picture < 150
    assert found[ink].mean() > 0.6
    assert found[:60].sum() == 0
    # A plain wall with a soft shadow has no text.
    wall = numpy.tile(numpy.linspace(90, 240, 640), (360, 1)).astype("uint8")
    assert vision._text(wall) == []


def test_a_crowd_does_not_make_the_words_small():
    faces = [(n / 8, 0.7, n / 8 + 0.05, 0.8) for n in range(8)]
    picture = numpy.full((32, 32), 40)
    found = captions.phrases(output_words(_timeline(), [_line("they might spread the work out")]))
    placed = captions.place(found, _picture_with(picture, picture, faces), 1280, 720)
    assert max(word["size"] for word in placed) >= 0.84 * captions.SIZES["wide"][1] * 720
    for x0, y0, x1, y1 in _boxes(placed):
        for left, top, right, bottom in faces:
            assert x1 < left * 1280 or x0 > right * 1280 or y1 < top * 720 or y0 > bottom * 720


def test_part_of_an_edit():
    timeline = apply_op(_timeline(), {"type": "remove", "in": 100, "out": 200})
    part = part_of(timeline, 80, 50)
    assert [(clip["in"], clip["out"]) for clip in part["clips"]] == [(80, 100), (200, 230)]
    assert total_frames(part_of(timeline, 5000, 50)) == 50
    assert total_frames(part_of(timeline, 0, 9999)) == total_frames(timeline)


def test_a_part_of_a_long_sentence_still_has_words():
    line = _line(" ".join(["word"] * 30), step=0.4)
    timeline = _timeline(12.0)
    part = part_of(timeline, 100, 50)
    assert output_words(part, [line]) == []
    words = output_words(part, lines_in(timeline, part, [line]))
    assert len(words) == 5
    assert all(0 <= word["start"] < 2 for word in words)


def test_no_speech_is_no_problem():
    assert captions.phrases([]) == []
    assert captions.place([], [], 1920, 1080) == []


def test_lines_that_overlap_still_show_every_word():
    lines = [_line("Put the phone there."), _line("And if you care.", start=0.3)]
    found = captions.phrases(output_words(_timeline(), lines))
    for word in captions.place(found, _seen(None), 1920, 1080):
        assert word["until"] - word["start"] > 0.1, word["text"]


def test_only_known_styles():
    timeline = _timeline(caption_style="big_small")
    assert timeline["caption_style"] == "big_small"
    with pytest.raises(EditError):
        apply_op(timeline, {"type": "set", "caption_style": "sparkle"})


@pytest.fixture(scope="module")
def grey_video(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("captions") / "grey.mp4")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=0x303030:s=640x360:r=25"]
        + ["-f", "lavfi", "-i", "sine=440", "-t", "6", "-c:v", "libx264", "-c:a", "aac", path],
        check=True,
    )
    return path


def _picture(path, at, size):
    data = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", str(at), "-i", path, "-frames:v", "1"]
        + ["-f", "rawvideo", "-pix_fmt", "gray", "-"],
        capture_output=True,
        check=True,
    ).stdout
    return numpy.frombuffer(data, "uint8").reshape(size[1], size[0]).astype(int)


@pytest.mark.parametrize("shape,size", [("source", (640, 360)), ("vertical", (1080, 1920))])
def test_ffmpeg_draws_the_words_where_they_were_planned(grey_video, monkeypatch, shape, size):
    monkeypatch.setenv("VIDEO_ENCODER", "cpu")
    line = _line("If you let people have their phones out.", step=0.25)
    timeline = _timeline(6.0, caption_style="big_small", shape=shape)
    plans = []
    place = captions.place
    monkeypatch.setattr(captions, "place", lambda *a: plans.append(place(*a)) or plans[0])
    path = video_clipper.render_timeline(
        grey_video, timeline, [line], output_name="test_captions.mp4"
    )
    try:
        last = max(word["start"] for word in plans[0])
        shown = [word for word in plans[0] if word["until"] > last + 0.2]
        ink = _picture(path, last + 0.2, size) > 150
        rows, columns = numpy.nonzero(ink)
        boxes = list(_boxes(shown))
        close = 0.006 * max(size)
        assert columns.min() == pytest.approx(min(box[0] for box in boxes), abs=close + 3)
        assert columns.max() == pytest.approx(max(box[2] for box in boxes), abs=close + 3)
        assert rows.min() == pytest.approx(min(box[1] for box in boxes), abs=close)
        assert rows.max() == pytest.approx(max(box[3] for box in boxes), abs=close)
        # Before the first word, and long after the last one, nothing is drawn.
        assert not (_picture(path, 5.5, size) > 150).any()
    finally:
        video_clipper.os.remove(path)


def test_the_clean_style_does_not_look_for_faces(grey_video, monkeypatch):
    monkeypatch.setenv("VIDEO_ENCODER", "cpu")
    monkeypatch.setattr(vision, "look_at_pieces", lambda *a, **k: pytest.fail("not needed"))
    path = video_clipper.render_timeline(
        grey_video, _timeline(6.0), [_line(TALK)], output_name="test_clean.mp4"
    )
    video_clipper.os.remove(path)


def test_pictures_are_read_once_and_seen_as_the_viewer_sees_them(grey_video, monkeypatch):
    # A face in the middle of the wide picture, 640 x 360.
    monkeypatch.setattr(vision, "_faces", lambda picture: [(288.0, 72.0, 352.0, 144.0)])
    timeline = apply_op(_timeline(6.0), {"type": "remove", "in": 50, "out": 100})
    looks = vision.look_at_pieces(grey_video, timeline)
    assert set(looks) == {*range(0, 50, 8), *range(104, 150, 8)}
    pictures = vision._pictures
    monkeypatch.setattr(vision, "_pictures", lambda *a, **k: pytest.fail("read again"))
    assert len(vision.look_at_pieces(grey_video, timeline, looks)) == len(looks)
    monkeypatch.setattr(vision, "_pictures", pictures)
    assert 72 in vision.look_at_pieces(grey_video, _timeline(6.0), looks)

    whole = [[(0, (0.0, 0.0, 1.0, 1.0))]] * 2
    seen = vision.seen_in_edit(timeline, looks, whole)
    assert [one["at"] for one in seen] == sorted(one["at"] for one in seen)
    assert seen[0]["faces"][0] == pytest.approx((0.45, 0.2, 0.55, 0.4))
    tall = video_clipper.crop_box("vertical", 0.5, 640, 360)
    seen = vision.seen_in_edit(timeline, looks, [[(0, tall)], [(0, (0.0, 0.0, 0.3, 1.0))]])
    assert seen[0]["faces"][0] == pytest.approx((0.342, 0.2, 0.658, 0.4), abs=0.01)
    assert seen[-1]["faces"] == []


def test_preview_apply_and_undo(tmp_path, grey_video, monkeypatch):
    monkeypatch.setenv("VIDEO_ENCODER", "cpu")
    app = server.create_app(data_dir=tmp_path / "data", vector_dir=tmp_path / "vector_db")
    project = app.state.store.create_project(
        "Captions",
        grey_video,
        {"title": "c", "segments": [_line(TALK)]},
        new_timeline(Fraction(25), 6),
    )
    url = f"/api/projects/{project}"
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:

        def preview(style, at=0):
            started = client.post(f"{url}/caption-preview", json={"style": style, "at": at})
            assert started.status_code == 202
            for _ in range(600):
                job = client.get(f"/api/jobs/{started.json()['job_id']}").json()
                if job["status"] in {"done", "failed"}:
                    return job
                time.sleep(0.05)
            raise AssertionError("The preview did not end.")

        assert client.post(f"{url}/caption-preview", json={"style": "x"}).status_code == 422
        bad = client.post(f"{url}/caption-preview", json={"style": "clean", "at": -1})
        assert bad.status_code == 422
        first = preview("big_small")
        assert first["status"] == "done", first
        shown = client.get(first["result"]["preview_url"])
        assert shown.status_code == 200 and shown.headers["content-type"] == "video/mp4"
        # A place after the last word still shows words. The older preview is gone.
        second = preview("clean", at=140)
        assert second["status"] == "done"
        assert client.get(first["result"]["preview_url"]).status_code == 404

        # A preview changes nothing.
        state = client.get(url).json()
        assert state["timeline"]["captions"] is False and state["can_undo"] is False
        assert state["clips"] == []

        op = {"type": "set", "captions": True, "caption_style": "big_small"}
        state = client.post(f"{url}/edits", json={"revision": state["revision"], "op": op}).json()
        assert state["timeline"]["caption_style"] == "big_small"
        assert state["undo_label"] == "Caption style"
        state = client.post(f"{url}/undo").json()
        assert state["timeline"]["captions"] is False
        assert "caption_style" not in state["timeline"]

        assert client.delete(url).status_code == 200
        assert client.get(second["result"]["preview_url"]).status_code == 404


def test_the_player_and_the_video_use_the_same_plan(tmp_path, grey_video, monkeypatch):
    monkeypatch.setenv("VIDEO_ENCODER", "cpu")
    app = server.create_app(data_dir=tmp_path / "data", vector_dir=tmp_path / "vector_db")
    project = app.state.store.create_project(
        "Plan",
        grey_video,
        {"title": "c", "segments": [_line(TALK)]},
        new_timeline(Fraction(25), 6),
    )
    url = f"/api/projects/{project}"
    folder = tmp_path / "data" / "captions" / project
    reads, plans = [], []
    look, render = vision._pictures, server.render_timeline
    monkeypatch.setattr(vision, "_pictures", lambda *a: reads.append(a) or look(*a))
    monkeypatch.setattr(
        server, "render_timeline", lambda *a, **k: plans.append(k["plan"]) or render(*a, **k)
    )
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:

        def finish(answer):
            assert answer.status_code == 202, answer.json()
            for _ in range(600):
                job = client.get(f"/api/jobs/{answer.json()['job_id']}").json()
                if job["status"] in {"done", "failed"}:
                    assert job["status"] == "done", job
                    return job
                time.sleep(0.05)
            raise AssertionError("The job did not end.")

        def edit(**op):
            revision = client.get(url).json()["revision"]
            answer = client.post(f"{url}/edits", json={"revision": revision, "op": op})
            assert answer.status_code == 200

        # Without this style there is nothing to do.
        assert client.post(f"{url}/caption-plan").json() == {"plan": None}
        edit(type="set", captions=True, caption_style="big_small")
        finish(client.post(f"{url}/caption-plan"))
        plan = client.post(f"{url}/caption-plan").json()["plan"]
        assert [word["text"] for word in plan["words"]][:3] == ["if", "you", "let"]
        assert plan["size"] == [640, 360]
        assert len(reads) == 1

        # The video takes the same plan and does not look at the pictures again.
        finish(client.post(f"{url}/render", json={"anyway": True}))
        assert plans[0]["words"] == plan["words"] and len(reads) == 1

        # After a cut there is a new plan, and only for known pictures nothing is read.
        edit(type="remove", **{"in": 0, "out": 25})
        finish(client.post(f"{url}/caption-plan"))
        assert client.post(f"{url}/caption-plan").json()["plan"]["words"] != plan["words"]
        assert len(reads) == 1

        # A broken file is made again.
        (folder / "plan.json").write_text("{", encoding="utf-8")
        (folder / "looks.npz").write_bytes(b"no")
        finish(client.post(f"{url}/caption-plan"))
        assert client.post(f"{url}/caption-plan").json()["plan"]["words"]

        font = client.get("/api/caption-font")
        assert font.status_code == 200 and font.content[:4] == b"OTTO"
        assert client.delete(url).status_code == 200
        assert not folder.exists()
