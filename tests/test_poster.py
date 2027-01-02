"""The caption styles of core/poster.py: rows, colors, places, the drawn line, the files."""

import subprocess
import time
from fractions import Fraction

import numpy
import pytest
from starlette.testclient import TestClient

import server
from core import caption_plan, captions, poster, spotlight, video_clipper
from core.timeline import EditError, apply_op, new_timeline, output_words
from utils.ffmpeg import ffmpeg_path

STYLES = ["signature", "magazine", "marker", "script"]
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
        color = poster.COLORS[poster.LOOKS[style]["color"]][False]
        assert all(tuple(word["ink"]) == tuple(color) for word in large)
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
    for style in ("magazine", "script"):
        assert not [word for word in _placed(style) if word["path"]]
    marker = [word["ink"][0] for word in _placed("marker") if word["path"]]
    assert set(marker) == {poster.COLORS["yellow"][False][0]}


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
def test_words_get_smaller_when_there_is_little_room_under_the_face(style):
    text = "using your audio we can create engaging TikTok captions for both of us"
    for word in _placed(style, text=text, seen=_seen([(0.3, 0.38, 0.65, 0.62)])):
        if not word["path"]:
            assert _ink(word)[1] >= 0.62 * 1920
            assert word["size"] >= 0.05 * 1080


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
    assert poster.color_of(_timeline("marker")) == "yellow"
    assert poster.color_of(_timeline("script")) == "white"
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
    assert len(keys) == 2 * len(STYLES)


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
    # The first moment at which a phrase is complete, before a line is drawn under it.
    lines_from = min([word["start"] for word in plan["words"] if word["path"]], default=99.0)
    until = min(
        until
        for until in {word["until"] for word in words}
        if until - 0.16 < lines_from
        and all(until - word["start"] > 0.3 for word in words if word["until"] == until)
    )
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


def _said(text, kind="tall"):
    """The phrases of this text, with the large word in capitals."""
    found = []
    for phrase in poster.phrases(output_words(_timeline(), [_line(text)]), kind):
        most = max(phrase["words"], key=lambda word: word["weight"])
        loud = most["weight"] > poster.MATTERS
        words = phrase["words"]
        found.append(
            " ".join(w["text"].upper() if loud and w is most else w["text"] for w in words)
        )
    return found


def test_a_phrase_does_not_end_before_the_words_that_belong_to_it():
    for text in (
        "I work with a lot of companies before we actually began the project",
        "he is a football player whose career ended in a scandal",
        "I shot a movie over the summer called Trust the Man",
        "and so I told my dad that I was hanging out with my kid",
    ):
        for phrase in _said(text)[:-1]:
            last = phrase.lower().split()[-1]
            assert last not in {"we", "a", "my", "the", "whose", "called", "that", "and"}, phrase
            assert not phrase.lower().endswith(("a lot", "hanging"))


def test_a_small_word_is_never_the_large_one():
    assert _said("that and let me") == ["that and let me"]
    words = [word for word in _placed("marker", text="that and let me") if not word["path"]]
    # Without a strong word: one size, and no color.
    assert len({word["size"] for word in words}) == 1
    assert {word["ink"][0] for word in words} == {"#FFFFFF"}
    large = {word for phrase in _said(TALK) for word in phrase.split() if word.isupper()}
    assert not large & {"THAT", "AND", "WAS", "TO"}


def _phrases(words):
    groups = {}
    for word in words:
        if not word["path"]:
            groups.setdefault(word["until"], []).append(word)
    return [groups[until] for until in sorted(groups)]


def _middle(group):
    left = min(word["x"] for word in group)
    return (left + max(word["x"] + word["width"] for word in group)) / 2


LONG = " ".join([TALK, "We went to the mountain with my daughter. It was a wonderful summer."])


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("size", [(1080, 1920), (1920, 1080)])
def test_words_stay_at_one_place_while_the_camera_stays(style, size):
    # The person moves a little, and the light behind the words changes.
    seen = _seen([(0.3, 0.15, 0.6, 0.45)], seconds=13)
    for number, one in enumerate(seen):
        move = 0.02 * (number % 3)
        one["faces"] = [(0.3 + move, 0.15 + move, 0.6 + move, 0.45 + move)]
        one["light"] = one["light"] + (230 if number % 7 == 0 else 60)
    groups = _phrases(_placed(style, size, LONG, seen))
    assert len(groups) >= 5
    middles = [_middle(group) for group in groups]
    heights = [sum(word["y"] for word in group) / len(group) for group in groups]
    assert max(middles) - min(middles) < 0.1 * size[0]
    assert max(heights) - min(heights) < 0.12 * size[1]
    assert len({word["dark"] for group in groups for word in group}) == 1


@pytest.mark.parametrize("style", STYLES)
def test_a_pattern_on_a_shirt_does_not_move_the_words_but_a_title_does(style):
    face, size = (0.35, 0.1, 0.65, 0.3), (1080, 1920)

    def heights(top, bottom, left, right):
        # The pattern is found in some pictures only, because the person moves.
        seen = _seen([face])
        for number, one in enumerate(seen):
            one["text"] = one["text"].copy()
            one["text"][top:bottom, left:right] = 255 if number % 9 < 4 else 0
        return [
            sum(word["y"] for word in group) / len(group)
            for group in _phrases(_placed(style, size, seen=seen))
        ]

    shirt = heights(12, 24, 11, 21)
    assert max(shirt) - min(shirt) < 0.12 * 1920
    for height in heights(25, 32, 0, 32):
        assert height < 26 / 32 * 1920


@pytest.mark.parametrize("style", STYLES)
def test_a_corrected_word_is_in_the_player_and_in_the_finished_video(
    style, grey_video, monkeypatch, tmp_path
):
    monkeypatch.setenv("VIDEO_ENCODER", "cpu")
    monkeypatch.setattr(video_clipper, "REEL_DIR", str(tmp_path))
    app = server.create_app(data_dir=tmp_path / "data", vector_dir=tmp_path / "vector_db")
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        line = _line("we have a great kwestion for you.")
        result = {"title": "Talk", "segments": [line], "transcript": line["text"]}
        store = client.app.state.store
        project = store.create_project("Talk", grey_video, result, _timeline(style, 6.0))
        url = f"/api/projects/{project}"

        def plan():
            for _ in range(200):
                answer = client.post(f"{url}/caption-plan", json={}).json()
                if "plan" in answer:
                    return [word["text"] for word in answer["plan"]["words"] if not word["path"]]
                time.sleep(0.1)
            raise AssertionError("no plan")

        def has(words, text):
            return any(word.lower() == text for word in words)

        assert has(plan(), "kwestion")
        body = {"line": 0, "word": 4, "was": "kwestion", "text": "question", "everywhere": False}
        answer = client.post(f"{url}/words", json=body)
        assert answer.status_code == 200, answer.text
        new = plan()
        assert has(new, "question") and not has(new, "kwestion")
        # The finished video is made from the same words.
        written = []
        write = poster.write
        monkeypatch.setattr(
            poster, "write", lambda placed, *a: written.extend(placed) or write(placed, *a)
        )
        saved = client.get(url).json()["segments"]
        video_clipper.render_timeline(grey_video, _timeline(style, 6.0), saved)
        assert has([word["text"] for word in written], "question")


def _large(words):
    """The size of the large word of each phrase."""
    sizes = [max((w["size"] for w in group if w["key"]), default=None) for group in _phrases(words)]
    return [size for size in sizes if size]


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("size", [(1080, 1920), (1920, 1080)])
def test_all_phrases_have_nearly_the_same_size(style, size):
    text = (
        "I work with people. We have a great question. It was misunderstood by my friends. " + LONG
    )
    # A hand moves through the picture, and sometimes the face is nearer.
    seen = _seen([(0.35, 0.12, 0.62, 0.42)], seconds=16)
    for number, one in enumerate(seen):
        if number % 5 == 0:
            one["busy"] = one["busy"].copy()
            one["busy"][18:26, 8:24] = 90
            one["faces"] = [(0.33, 0.12, 0.64, 0.47)]
    words = _placed(style, size, text, seen)
    large = _large(words)
    assert len(large) >= 6
    assert max(large) <= 1.5 * min(large)
    least = {1080: 0.069, 1920: 0.059}[size[0]] * 1080
    assert min(word["size"] for word in words if not word["path"]) >= least


def test_a_long_word_does_not_make_the_words_beside_it_small():
    words = _placed(
        "marker", text="It was widely misunderstood by people. We have a question for you."
    )
    small = {word["size"] for word in words if not word["key"] and not word["path"]}
    assert max(small) <= 1.35 * min(small)


def test_phrases_end_where_a_person_rests():
    for text, never in (
        ("and it's so much fun to be around you", "much"),
        ("let me give you two examples of what I mean", "two"),
        ("if you put in a complicated question you get a simple answer", "complicated"),
        ("treat yourself like an Olympic athlete when it is game time", "like"),
        ("with climate change and anti-vaxing we cannot talk about that", "and"),
        ("please you're ruining what I believe in my friend", "what"),
    ):
        ends = [phrase.lower().split()[-1] for phrase in _said(text)[:-1]]
        assert never not in ends, _said(text)


def test_words_may_stand_beside_a_big_face_in_a_wide_picture():
    words = _placed("signature", (1920, 1080), seen=_seen([(0.08, 0.1, 0.4, 0.86)]))
    for word in words:
        if not word["path"]:
            assert word["x"] > 0.4 * 1920 or word["y"] - word["size"] > 0.86 * 1080
            assert word["size"] >= 0.059 * 1080


@pytest.mark.parametrize("style", STYLES)
def test_words_leave_a_very_large_title_and_come_back(style):
    """A white box with a big name between two shots of a person, in a vertical video."""
    seen, text = _seen(seconds=18), " ".join([TALK] * 3)
    empty = numpy.zeros((32, 32), "uint8")
    written, light = empty.copy(), empty.copy()
    written[15:25, 2:30], light[13:27, 1:31] = 255, 255
    title = [(0.05, 0.45, 0.95, 0.8)]
    for one in seen:
        place = int(one["at"] // 6)
        one["new"] = one["at"] if one["at"] in (6, 12) else None
        one["faces"] = [] if place == 1 else [(0.35, 0.2, 0.65, 0.42)]
        if place == 1:
            one |= {"text": written, "light": light, "titles": title}
    said = [_line(text)]
    found = poster.phrases(output_words(_timeline(seconds=60.0), said), "tall")
    words = poster.place(found, seen, 1080, 1920, style, poster.LOOKS[style]["color"])
    words = [word for word in words if not word["path"]]
    during = [word for word in words if 6.1 < word["start"] and word["until"] < 12]
    assert during
    for word in during:
        _, top, _, bottom = _ink(word)
        assert bottom <= 15 / 32 * 1920 + 12 or top >= 25 / 32 * 1920 - 12
    before = [_ink(word)[1] for word in words if word["until"] <= 6]
    after = [_ink(word)[1] for word in words if word["start"] > 12.1]
    assert abs(numpy.median(before) - numpy.median(after)) < 0.08 * 1920
