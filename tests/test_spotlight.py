"""The caption style "spotlight": phrases, the time of the color, the place, and the picture."""

import subprocess
from fractions import Fraction

import numpy
import pytest

from core import captions, spotlight, video_clipper, vision
from core.timeline import CAPTION_COLORS, EditError, apply_op, new_timeline, output_words
from utils.ffmpeg import ffmpeg_path


def _line(text, start=0.0, step=0.3):
    words = [[start + step * n, start + step * n + 0.25, w] for n, w in enumerate(text.split())]
    return {"start": start, "end": words[-1][1], "text": text, "words": words}


def _timeline(seconds=12.0, **settings):
    timeline = new_timeline(Fraction(25), seconds)
    return apply_op(
        timeline, {"type": "set", "captions": True, "caption_style": "spotlight", **settings}
    )


def _phrases(text, kind="tall", step=0.3):
    return spotlight.phrases(output_words(_timeline(), [_line(text, step=step)]), kind)


def _seen(faces=(), text=None, seconds=12):
    empty = numpy.zeros((32, 32), "uint8")
    return [
        {"at": n / 3, "faces": list(faces), "light": empty, "busy": empty, "new": None}
        | {"text": empty if text is None else text}
        for n in range(int(seconds * 3))
    ]


@pytest.mark.parametrize("kind", ["tall", "even", "wide"])
def test_phrases_are_short_and_have_every_word(kind):
    text = "I shot a movie over the summer and we talked with Barack Obama about these days"
    found = _phrases(text, kind)
    parts = [" ".join(word["text"] for word in phrase["words"]) for phrase in found]
    assert " ".join(parts) == text
    assert max(map(len, parts)) <= spotlight.FORMS[kind][3]
    assert any("Barack Obama" in part for part in parts)
    assert not any(part.split()[-1] in {"the", "a", "with", "and"} for part in parts[:-1])


def test_a_very_short_sentence_is_not_alone():
    lines = [_line("I run a business.", 0, 0.25), _line("right?", 1.0), _line("I do a lot", 1.2)]
    found = spotlight.phrases(output_words(_timeline(), lines), "tall")
    assert all(phrase["end"] - phrase["start"] >= 0.5 for phrase in found)


@pytest.mark.parametrize("step", [0.02, 0.1, 0.4])
def test_the_color_goes_from_word_to_word(step):
    for phrase in _phrases("they might spread the work out a little like this", step=step):
        words = phrase["words"]
        assert words[0]["on"] == phrase["start"] and words[-1]["off"] <= phrase["end"] + 1e-6
        for word, after in zip(words, words[1:], strict=False):
            assert word["on"] < word["off"] <= after["on"] + 1e-6
        if phrase["end"] - phrase["start"] > 0.1 * (len(words) + 1):
            assert min(word["off"] - word["on"] for word in words) >= 0.099


def test_the_color_goes_when_nobody_speaks():
    words = [[0.0, 0.3, "wait"], [0.95, 1.2, "what"]]
    line = {"start": 0, "end": 1.2, "text": "wait what", "words": words}
    words = spotlight.phrases(output_words(_timeline(), [line]), "tall")[0]["words"]
    assert words[0]["off"] == pytest.approx(0.5)


@pytest.mark.parametrize("size", [(1080, 1920), (1920, 1080), (1080, 1080)])
def test_words_stand_in_the_middle_and_inside_the_picture(size):
    width, height = size
    found = _phrases(
        "when you come on the podcast and hang with everybody", captions.kind_of(*size)
    )
    placed = spotlight.place(found, _seen(), width, height)
    for until in {word["until"] for word in placed}:
        for y in {word["y"] for word in placed if word["until"] == until}:
            row = [word for word in placed if word["until"] == until and word["y"] == y]
            left, right = row[0]["x"], row[-1]["x"] + row[-1]["width"]
            assert left >= 0.05 * width and right <= 0.95 * width
            assert (left + right) / 2 == pytest.approx(width / 2, abs=2)
            for word, after in zip(row, row[1:], strict=False):
                # A word that grows does not touch the next one.
                assert after["x"] - word["x"] - word["width"] > 0.03 * word["width"]
    # All phrases stand at the same height.
    middles = []
    for until in {word["until"] for word in placed}:
        rows = {word["y"] for word in placed if word["until"] == until}
        middles.append(sum(rows) / len(rows))
    assert max(middles) - min(middles) <= 2


def test_words_go_away_from_a_face_and_from_text():
    found = _phrases("called Trust the Man")
    usual = spotlight.place(found, _seen(), 1080, 1920)[0]["y"]
    face = (0.2, 0.55, 0.8, 0.78)
    for word in spotlight.place(found, _seen([face]), 1080, 1920):
        assert word["y"] < 0.55 * 1920 or word["y"] - 0.73 * word["size"] > 0.78 * 1920
    sign = numpy.zeros((32, 32), "uint8")
    sign[20:25] = 255
    for word in spotlight.place(found, _seen(text=sign), 1080, 1920):
        assert word["y"] != usual
        assert word["y"] < 20 * 60 or word["y"] - 0.73 * word["size"] > 25 * 60


def test_only_known_colors():
    assert tuple(spotlight.COLORS) == CAPTION_COLORS
    for color in CAPTION_COLORS:
        assert _timeline(caption_color=color)["caption_color"] == color
    with pytest.raises(EditError):
        _timeline(caption_color="pink")


def test_words_that_look_like_commands_are_only_text(tmp_path):
    found = _phrases("look {\\b1} at\\N this")
    placed = spotlight.place(found, _seen(), 1080, 1920)
    path = tmp_path / "words.ass"
    assert spotlight.write(placed, 0, 12, 1080, 1920, str(path))
    lines = [line for line in path.read_text("utf-8").splitlines() if line.startswith("Dialogue")]
    for line in lines:
        text = line.split("}", 1)[1]
        assert "{" not in text and "\\" not in text
    assert not spotlight.write(placed, 20, 30, 1080, 1920, str(path))


@pytest.fixture(scope="module")
def grey_video(tmp_path_factory):
    path = tmp_path_factory.mktemp("spotlight") / "grey.mp4"
    source = "color=c=0x404040:size=1920x1080:rate=25:duration=4"
    command = [ffmpeg_path(), "-v", "error", "-f", "lavfi", "-i", source]
    command += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono", "-shortest", str(path)]
    subprocess.run(command, check=True)
    return str(path)


@pytest.mark.parametrize("color", CAPTION_COLORS)
def test_the_video_shows_the_word_that_is_said_in_color(grey_video, monkeypatch, tmp_path, color):
    monkeypatch.setenv("VIDEO_ENCODER", "cpu")
    monkeypatch.chdir(tmp_path)
    for folder in (video_clipper.CLIP_DIR, video_clipper.REEL_DIR):
        (tmp_path / folder).mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(vision, "_faces", lambda picture: [])
    timeline = new_timeline(Fraction(25), 4)
    change = {"type": "set", "captions": True, "caption_style": "spotlight", "caption_color": color}
    timeline = apply_op(timeline, change)
    lines = [_line("called Trust the Man", 0.2, 0.5)]
    plan = video_clipper.plan_captions(grey_video, timeline, lines)
    made = video_clipper.render_timeline(grey_video, timeline, lines, plan=plan)
    word = next(word for word in plan["words"] if word["text"] == "Trust")
    other = next(word for word in plan["words"] if word["text"] == "called")
    at = (word["on"] + word["off"]) / 2
    command = [ffmpeg_path(), "-v", "error", "-ss", f"{at}", "-i", made, "-frames:v", "1"]
    command += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(command, check=True, capture_output=True).stdout
    picture = numpy.frombuffer(raw, "uint8").reshape(1080, 1920, 3).astype(int)

    for one, name in ((word, 0), (other, 1)):
        wanted = spotlight.COLORS[color][name]
        wanted = numpy.array([int(wanted[i : i + 2], 16) for i in (1, 3, 5)])
        x0, x1 = int(one["x"]), int(one["x"] + one["width"])
        part = picture[int(one["y"] - 0.7 * one["size"]) : int(one["y"]), x0:x1].reshape(-1, 3)
        # The inside of the letters is a good part of the place of a word.
        alike = (abs(part - wanted).max(axis=1) < 30).mean()
        assert alike > 0.25, (one["text"], alike)
