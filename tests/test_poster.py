"""The caption styles "signature" and "magazine": rows, colors, places, the drawn line, the files."""

import subprocess
from fractions import Fraction

import numpy
import pytest
from starlette.testclient import TestClient

import server
from core import caption_plan, captions, poster, spotlight, video_clipper
from core.timeline import EditError, apply_op, new_timeline, output_words
from utils.ffmpeg import ffmpeg_path

STYLES = ["signature", "magazine"]
TALK = "I had an existential crisis. I realized that I was going to die one day and that really scared me."


def _line(text, start=0.0, step=0.35):
    words = [[start + step * n, start + step * n + 0.3, w] for n, w in enumerate(text.split())]
    return {"start": start, "end": words[-1][1], "text": text, "words": words}


def _timeline(style="signature", seconds=12.0, **settings):
    change = {"type": "set", "captions": True, "caption_style": style, **settings}
    return apply_op(new_timeline(Fraction(25), seconds), change)


def _seen(faces=(), light=0, seconds=12):
    empty = numpy.zeros((32, 32), "uint8")
    return [
        {"at": n / 3, "faces": list(faces), "light": empty + light, "busy": empty, "text": empty}
        | {"new": None}
        for n in range(int(seconds * 3))
    ]


def _placed(style, size=(1080, 1920), text=TALK, seen=None, color=None):
    found = poster.phrases(output_words(_timeline(), [_line(text)]), captions.kind_of(*size))
    color = color or poster.LOOKS[style]["color"]
    return poster.place(found, seen or _seen(), *size, style, color)


def _ink(word):
    """The box of the letters that are really drawn."""
    _, high, low = poster._shape(word["text"], word["font"], word["size"])
    columns = numpy.flatnonzero(high < 10**5)
    left = word["x"] - round(0.4 * word["size"])
    return left + columns[0], word["y"] + high.min(), left + columns[-1], word["y"] + low.max()


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("size", [(1080, 1920), (1920, 1080), (1080, 1080)])
def test_every_word_is_there_once_and_inside_the_picture(style, size):
    words = [word for word in _placed(style, size) if not word["path"]]
    said = " ".join(word["text"] for word in sorted(words, key=lambda word: word["start"]))
    assert said.lower().replace(".", "") == TALK.lower().replace(".", "")
    for word in words:
        left, top, right, bottom = _ink(word)
        assert left >= 0 and top >= 0 and right <= size[0] and bottom <= size[1]
        assert word["start"] < word["until"]


@pytest.mark.parametrize("style", STYLES)
def test_one_word_of_each_phrase_is_large_and_has_the_color(style):
    words = [word for word in _placed(style) if not word["path"]]
    for end in {word["until"] for word in words}:
        phrase = [word for word in words if word["until"] == end]
        large = [word for word in phrase if word["key"]]
        # "I did": one letter goes into the large row.
        assert len([word for word in large if len(word["text"]) > 1]) == 1
        assert all(word["ink"][0] != "#FFFFFF" for word in large)
        assert all(word["size"] < large[0]["size"] for word in phrase if not word["key"])
    other = [word["text"] for word in words if not word["key"]]
    assert all(text == text.upper() for text in other) == (style == "magazine")


def test_rows_do_not_cover_each_other():
    look = poster.LOOKS["magazine"]
    words = poster.phrases(output_words(_timeline(), [_line("the whole story for you")]), "tall")
    block = poster._block(words[0]["words"], look, 300, 900, 60)
    boxes = {}
    for word in block["words"]:
        boxes.setdefault(word["y"], []).append(word)
    assert len(boxes) > 1
    picture = numpy.zeros((2000, 2000), "uint8")
    for row in boxes.values():
        now = numpy.zeros_like(picture)
        for word in row:
            _, high, low = poster._shape(word["text"], word["font"], word["size"])
            for column, (top, bottom) in enumerate(zip(high, low, strict=True)):
                if top < 10**5:
                    x = round(word["x"]) - round(0.4 * word["size"]) + column + 400
                    now[round(word["y"]) + top + 400 : round(word["y"]) + bottom + 400, x] = 1
        picture += now
    assert picture.max() == 1


def test_the_line_comes_at_the_end_of_a_sentence_and_only_there():
    words = _placed("signature")
    lines = [word for word in words if word["path"]]
    assert 1 <= len(lines) <= 2
    for line in lines:
        before = [w for w in words if w["until"] == line["until"] and not w["path"]]
        assert before[-1]["text"].endswith(".") or any(w["text"].endswith(".") for w in before)
        assert line["start"] > max(word["start"] for word in before)
        assert line["until"] - line["start"] >= poster.LINE_SECONDS + poster.LINE_SEEN - 1e-6
        assert len(line["path"]) == 3
    assert not [word for word in _placed("magazine") if word["path"]]


def test_no_line_when_the_video_ends_at_once():
    words = _placed("signature", text="that really scared me.", seen=_seen(seconds=1.4))
    assert words and not [word for word in words if word["path"]]


@pytest.mark.parametrize("style", STYLES)
def test_words_keep_off_the_face(style):
    face = (0.3, 0.2, 0.7, 0.5)
    for word in _placed(style, seen=_seen([face])):
        if not word["path"]:
            assert _ink(word)[1] > 0.5 * 1920


@pytest.mark.parametrize("style", STYLES)
def test_on_a_white_wall_the_letters_are_dark(style):
    for word in _placed(style, seen=_seen(light=240)):
        assert word["dark"] and not word["glow"]
        assert sum(int(word["ink"][0][n : n + 2], 16) for n in (1, 3, 5)) < 400


def test_letters_that_a_small_font_does_not_have():
    assert poster._letters_for("display", "crisis") == "display"
    assert poster._letters_for("serif", "\u0434\u0430") == "slanted"


def test_the_color_of_each_style():
    assert poster.color_of(_timeline("signature")) == "red"
    assert poster.color_of(_timeline("magazine")) == "yellow"
    chosen = _timeline("signature", caption_color="green")
    assert poster.color_of(chosen) == "green"
    # Another style starts with its own color. The same style keeps what the user chose.
    again = apply_op(chosen, {"type": "set", "caption_style": "signature"})
    other = apply_op(chosen, {"type": "set", "caption_style": "magazine"})
    assert poster.color_of(again) == "green" and poster.color_of(other) == "yellow"
    with pytest.raises(EditError):
        _timeline("signature", caption_color="pink")
    assert set(poster.COLORS) == set(spotlight.COLORS)


def test_a_new_color_needs_a_new_plan(tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    keys = {
        caption_plan._plan_key(str(video), _timeline(style, caption_color=color), [_line(TALK)])
        for style in STYLES
        for color in ("red", "green")
    }
    assert len(keys) == 4


@pytest.fixture(scope="module")
def grey_video(tmp_path_factory):
    path = tmp_path_factory.mktemp("poster") / "grey.mp4"
    command = [ffmpeg_path(), "-v", "error", "-y", "-f", "lavfi", "-i"]
    command += ["color=0x404040:s=640x360:r=25:d=6", "-f", "lavfi", "-i", "sine=d=6"]
    subprocess.run([*command, "-shortest", str(path)], check=True)
    return str(path)


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("shape", ["source", "vertical"])
def test_the_finished_video_shows_the_words_where_the_plan_says(
    style, shape, grey_video, monkeypatch, tmp_path
):
    cv2 = pytest.importorskip("cv2")
    monkeypatch.setenv("VIDEO_ENCODER", "cpu")
    monkeypatch.setattr(video_clipper, "REEL_DIR", str(tmp_path))
    timeline = _timeline(style, 6.0, shape=shape)
    lines = [_line("we have a great question for you.")]
    crops = [[(0, 0.5)]] if shape == "vertical" else None
    plan = video_clipper.plan_all(grey_video, timeline, lines, crops)
    film = cv2.VideoCapture(
        video_clipper.render_timeline(grey_video, timeline, lines, crops=crops, plan=plan)
    )
    words = [word for word in plan["words"] if not word["path"]]
    until = min(word["until"] for word in words)
    now = [word for word in words if word["until"] == until]
    film.set(cv2.CAP_PROP_POS_FRAMES, int((until - 0.16) * 25))
    picture = film.read()[1].astype(int)
    film.release()
    drawn = numpy.argwhere((picture.max(axis=2) - 64) > 90)
    boxes = [_ink(word) for word in now]
    scale = picture.shape[1] / plan["size"][0]
    left, top = min(box[0] for box in boxes) * scale, min(box[1] for box in boxes) * scale
    right = max(box[2] for box in boxes) * scale
    near = 0.012 * picture.shape[1] + 2
    assert abs(drawn[:, 1].min() - left) < near and abs(drawn[:, 1].max() - right) < near
    assert abs(drawn[:, 0].min() - top) < near


def test_the_page_gets_the_fonts(tmp_path):
    app = server.create_app(data_dir=tmp_path / "data", vector_dir=tmp_path / "vector_db")
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        for name, (file, *_) in poster.FONTS.items():
            answer = client.get(f"/api/caption-font/{name}")
            assert answer.status_code == 200
            assert answer.content == (poster.FOLDER / file).read_bytes()
        assert client.get("/api/caption-font/spotlight").content[:4] == b"OTTO"
        assert client.get("/api/caption-font/other").status_code == 404


def test_spotlight_does_not_mix_two_sentences():
    lines = [_line("your belief system", 0, 0.4), _line("Exactly.", 1.3)]
    lines += [_line("That is good for all of us", 1.7)]
    lines[0]["words"][-1][2] = "system."
    found = spotlight.phrases(output_words(_timeline("spotlight"), lines), "tall")
    parts = [" ".join(word["text"] for word in phrase["words"]) for phrase in found]
    assert not any("system Exactly" in part for part in parts)
    assert " ".join(parts).replace(".", "").lower() == (
        "your belief system exactly that is good for all of us"
    )
