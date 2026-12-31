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


def test_words_leave_before_the_next_camera():
    seen = _seen((0.36, 0.24, 0.64, 0.42), 4)
    noise = numpy.random.default_rng(1)
    first, second = noise.integers(0, 255, (2, 32, 32), "uint8")
    for one in seen:
        one["light"] = first if one["at"] < 1.5 else second
    found = [{"words": captions.tidy([{"start": 0.2, "end": 0.9, "text": "Hello", "line": 0}])}]
    found[0] |= {"start": 0.2, "end": 2.5}
    placed = captions.place(found, seen, 1080, 1920)
    assert 0.9 <= placed[0]["until"] <= 1.5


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
    monkeypatch.setattr(vision, "heads_in_edit", lambda *a, **k: pytest.fail("not needed"))
    path = video_clipper.render_timeline(
        grey_video, _timeline(6.0), [_line(TALK)], output_name="test_clean.mp4"
    )
    video_clipper.os.remove(path)


def test_heads_are_found_in_the_picture_that_the_viewer_sees(grey_video, monkeypatch):
    monkeypatch.setattr(vision, "_faces", lambda picture: [(36.0, 64.0, 72.0, 128.0)])
    timeline = apply_op(_timeline(6.0), {"type": "remove", "in": 50, "out": 100})
    views = [video_clipper._crop("vertical", [(0, 0.5)], resize=False)] * 2
    seen = vision.heads_in_edit(grey_video, timeline, views, (180, 320))
    assert seen[0]["faces"] == [(0.2, 0.2, 0.4, 0.4)]
    times = [one["at"] for one in seen]
    assert times == sorted(times) and 3.6 < times[-1] < 4.0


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
