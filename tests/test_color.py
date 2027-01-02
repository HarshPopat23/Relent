"""Color: repair of each camera, the six looks, natural skin, and the same picture in every place."""

import subprocess
import time

import cv2
import numpy
import pytest
from starlette.testclient import TestClient

import server
from core import caption_plan, color, color_chat, video_clipper, vision
from core.edit_chat import is_command
from core.review import make_proposal
from core.timeline import COLOR_LOOKS, EditError, apply_op, part_of
from utils.ffmpeg import _color_facts, ffmpeg_path

# Light and dark skin, a grey wall, white paper, a dark jacket, blue and green things.
COLORS = [(224, 172, 140), (120, 76, 52), (128, 128, 128), (236, 236, 236), (28, 28, 30)]
COLORS += [(50, 90, 170), (70, 130, 70), (90, 90, 90), (170, 170, 170), (60, 60, 60)]


def _looks(change=lambda light: light, count=6, skin=(200, 146, 122), shift=0):
    """What vision.look_at_pieces finds in a room with a person, as the camera "change" sees it."""

    def camera(pixels):
        light = numpy.clip(change(color.to_light(numpy.asarray(pixels, float) / 255)), 0, 1)
        return numpy.rint(color.from_light(light) * 255).astype(numpy.uint8)

    row = [COLORS[(x // 4 + y // 4 + shift) % 10] for y in range(24) for x in range(40)]
    picture = camera(row).reshape(24, 40, 3)
    tones = numpy.percentile(color.lab_of(picture.reshape(-1, 3))[:, 0], color.SHARES)
    face = camera([skin] * 36).reshape(6, 6, 3)
    one = {"colors": picture, "tones": tones, "skin": face, "cut": -1, "camera": -1}
    return {number * 10: dict(one) for number in range(count)}


def _timeline(*clips, **more):
    clips = clips or ((0, 60),)
    found = [{"id": number, "in": a, "out": b} for number, (a, b) in enumerate(clips, start=1)]
    timeline = {"version": 1, "rate": "30/1", "length": 300, "shape": "source", "captions": False}
    return {**timeline, "clips": found, "next_id": 9, **more}


def _plan(looks, look="clean", strength=100, timeline=None, **more):
    settings = {"look": look, "strength": strength, "warmth": 0, "light": 0, **more}
    timeline = {**(timeline or _timeline()), "color": settings}
    return color.plan(timeline, color.study(timeline, looks))


def _after(looks, one):
    """The colors of the picture with the colors of this plan."""
    picture = next(iter(looks.values()))["colors"]
    return color.lab_of(color.apply(picture, color.table(one)).reshape(-1, 3))


def test_a_good_picture_is_not_changed_at_all():
    plan = _plan(_looks())
    assert color.nothing(plan[0]) and plan[0]["fix"]["why"] == []
    assert color.filters(plan, 0, 60, str, {"matrix": "bt709", "told": True, "full": False}) == ""
    assert color.for_player(plan)["cameras"] == [{"spans": [(0, 60)], "table": None}]


@pytest.mark.parametrize(
    ("change", "why"),
    [
        (lambda light: light * [1.28, 1, 0.6], "too yellow"),
        (lambda light: light * [0.72, 1, 1.45], "too blue"),
        (lambda light: light * 0.3, "too dark"),
        (lambda light: color.from_lab(color.to_lab(light) * 0.58 + [0.27, 0, 0]), "grey and flat"),
    ],
)
def test_a_camera_with_a_mistake_is_repaired(change, why):
    good = color.lab_of(next(iter(_looks().values()))["colors"].reshape(-1, 3))
    looks = _looks(change)
    plan = _plan(looks)
    assert why in plan[0]["fix"]["why"]
    wrong = color.lab_of(next(iter(looks.values()))["colors"].reshape(-1, 3))

    def away(values):
        return numpy.sqrt(((values - good) ** 2).sum(axis=1)).mean()

    assert away(_after(looks, plan[0])) < 0.8 * away(wrong)


def test_a_dark_studio_is_a_choice_and_gets_much_less_light():
    looks = _looks()
    for one in looks.values():
        # One lamp on a person in a black room.
        one["tones"] = numpy.array([0, 0, 0.02, 0.04, 0.06, 0.1, 0.2, 0.5, 0.58, 0.62, 0.65])
    assert _plan(looks)[0]["fix"]["white"] > 0.9


@pytest.mark.parametrize("look", color.LOOKS)
@pytest.mark.parametrize("skin", [(236, 190, 165), (200, 146, 122), (120, 76, 60), (74, 46, 38)])
def test_skin_stays_natural_in_every_look(look, skin):
    looks = _looks(skin=skin)
    plan = _plan(looks, look, 100)
    before = color.lab_of([skin])
    after = color.lab_of(color.apply(numpy.uint8([[skin]]), color.table(plan[0]))[0])
    if look == "mono":
        assert abs(after[0, 1:]).max() < 0.004
        return
    turned = abs(color.hue_of(*after[0, 1:]) - color.hue_of(*before[0, 1:]))
    assert turned <= color.MOST_HUE + 1
    # Nobody gets another skin: no person is made much lighter or darker.
    assert abs(after[0, 0] - before[0, 0]) < 0.13


def test_the_looks_are_different_and_black_stays_black():
    looks, seen = _looks(), {}
    for look in color.LOOKS[1:]:
        one = _plan(looks, look, 75)[0]
        seen[look] = _after(looks, one)
        ends = color.apply(numpy.uint8([[[0, 0, 0], [255, 255, 255]]]), color.table(one))[0]
        assert ends[0].max() <= 6 and ends[1].min() >= 232
    names = list(seen)
    for number, name in enumerate(names):
        for other in names[number + 1 :]:
            assert numpy.sqrt(((seen[name] - seen[other]) ** 2).sum(axis=1)).mean() > 0.015
    assert seen["bright"][:, 0].mean() > seen["moody"][:, 0].mean() + 0.05
    assert abs(seen["mono"][:, 1:]).max() < 0.005


def test_no_strength_means_no_look():
    looks = _looks()
    assert numpy.abs(color.table(_plan(looks, "cinema", 0)[0]) - color._grid()).max() < 1e-6


def test_a_camera_that_comes_back_has_exactly_the_same_colors():
    looks = _looks(count=9)
    other = _looks(lambda light: light * [1.28, 1, 0.6], count=9, shift=5)
    for frame in (30, 40, 50):
        looks[frame] = other[frame]
    looks[30]["camera"], looks[60]["camera"] = 30, 60
    plan = _plan(looks, "warm", 75, _timeline((0, 90)))
    assert [one["spans"] for one in plan] == [[(0, 30), (60, 90)], [(30, 60)]]
    shown = color.for_player(plan)
    assert len(shown["tables"]) == 2 and shown["points"] == color.POINTS
    when = color.filters(plan, 0, 90, str, {"matrix": "bt709", "told": False, "full": False})
    assert "between(n,0,29)+between(n,60,89)" in when and "between(n,30,59)" in when


def test_the_edit_keeps_color_through_split_cut_and_undo():
    timeline = apply_op(_timeline((0, 90), (100, 200)), {"type": "color", "look": "cinema"})
    assert timeline["color"] == {"look": "cinema", "strength": 75, "warmth": 0, "light": 0}
    one = apply_op(timeline, {"type": "color", "look": "mono", "clip": 2, "strength": 60})
    assert "color" not in one["clips"][0] and one["clips"][1]["color"]["look"] == "mono"
    parts = apply_op(one, {"type": "split", "clip": 2, "at": 150})["clips"]
    assert [clip.get("color", {}).get("look") for clip in parts] == [None, "mono", "mono"]
    cut = apply_op(one, {"type": "remove", "in": 130, "out": 160})["clips"]
    assert [clip["color"]["look"] for clip in cut[1:]] == ["mono", "mono"]
    assert part_of(one, 100, 20)["clips"][0]["color"]["look"] == "mono"
    off = apply_op(one, {"type": "color", "look": None, "clip": 2})
    assert color.settings_of(off, off["clips"][1]) is None and color.used(off)
    whole = apply_op(off, {"type": "color", "look": None})
    assert not color.used(whole) and "color" not in whole["clips"][1]


@pytest.mark.parametrize(
    "op", [{"look": "sepia"}, {"strength": 101}, {"warmth": 51}, {"light": 0.5}, {"strength": True}]
)
def test_wrong_settings_are_refused(op):
    with pytest.raises(EditError):
        apply_op(_timeline(), {"type": "color", "look": "warm", **op})


def test_the_looks_have_the_same_names_everywhere():
    assert color.LOOKS == COLOR_LOOKS and set(color.NAMES) == set(COLOR_LOOKS)


@pytest.mark.parametrize(
    ("request_text", "about_color", "rest"),
    [
        ("make it warmer", "make it warmer", ""),
        ("cut the intro and make it warmer", "make it warmer", "cut the intro"),
        ("black and white", "black and white", ""),
        ("teal and orange, then make it vertical", "teal & orange", "make it vertical"),
        ("remove the color", "remove the color", ""),
        (
            "cut the part where he says make it warmer",
            "",
            "cut the part where he says make it warmer",
        ),
        ("remove the part about color theory", "", "remove the part about color theory"),
        ("make the captions brighter", "", "make the captions brighter"),
        ("make the sky blue", "", "make the sky blue"),
        ("keep only the warm up", "", "keep only the warm up"),
    ],
)
def test_the_chat_finds_what_is_about_color(request_text, about_color, rest):
    assert color_chat.split_request(request_text, is_command) == (about_color, rest)


@pytest.mark.parametrize(
    ("request_text", "expected"),
    [
        ("make it warmer", {"look": "clean", "warmth": 18}),
        ("make it a bit cooler", {"look": "clean", "warmth": -9}),
        ("it is too dark", {"look": "clean", "light": 18}),
        ("make it look like a movie", {"look": "cinema", "strength": 75}),
        ("fix the colors", {"look": "clean", "strength": 100}),
        ("black and white", {"look": "mono"}),
    ],
)
def test_the_chat_makes_an_edit_for_the_review(request_text, expected):
    edits, reply = color_chat.plan_color(request_text, _timeline())
    assert reply == "" and edits[0]["op"].items() >= expected.items()
    lines = [{"start": 0.1, "end": 1.0, "text": "Hello you"}]
    proposal = make_proposal(_timeline(), 1, lines, edits, request_text)
    assert [change["label"] for change in proposal["changes"]] == [edits[0]["label"]]


def test_the_chat_goes_on_from_the_color_that_is_there():
    timeline = apply_op(_timeline(), {"type": "color", "look": "cinema", "warmth": 10})
    op = color_chat.plan_color("make it warmer", timeline)[0][0]["op"]
    assert (op["look"], op["warmth"]) == ("cinema", 28)
    assert color_chat.plan_color("no color", timeline)[0][0]["op"] == {
        "type": "color",
        "look": None,
    }
    assert color_chat.plan_color("no color", _timeline()) == ([], "This edit has no color look.")
    assert color_chat.plan_color("cinema look", timeline)[1] == "The look is Cinema already."


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("yuv420p(progressive), 1920x1080", ("bt709", False, False)),
        ("yuv420p(progressive), 640x360", ("smpte170m", False, False)),
        ("yuv420p(tv, bt709, progressive), 640x360", ("bt709", True, False)),
        ("yuvj420p(pc, bt470bg/unknown/unknown), 1280x720", ("smpte170m", True, False)),
        ("yuv420p10le(tv, bt2020nc/bt2020/arib-std-b67), 1920x1080", ("bt2020", True, True)),
    ],
)
def test_how_a_video_writes_its_colors(line, expected):
    size = [int(part) for part in line.rsplit(" ", 1)[1].split("x")]
    facts = _color_facts(f"Stream #0:0: Video: h264 (High), {line}", *size)
    assert (facts["matrix"], facts["told"], facts["hdr"]) == expected


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    path = tmp_path_factory.mktemp("color") / "cards.mp4"
    command = [ffmpeg_path(), "-v", "error", "-y", "-f", "lavfi", "-i"]
    command += ["testsrc2=s=640x360:r=25:d=4", "-f", "lavfi", "-i", "sine=d=4"]
    subprocess.run([*command, "-pix_fmt", "yuv420p", "-shortest", str(path)], check=True)
    return str(path)


def _frame(path, number):
    film = cv2.VideoCapture(path)
    film.set(cv2.CAP_PROP_POS_FRAMES, number)
    picture = film.read()[1]
    film.release()
    return picture.astype(float)


def test_the_finished_video_has_the_look_only_where_it_is_wanted(video, tmp_path, monkeypatch):
    monkeypatch.setattr(video_clipper, "REEL_DIR", str(tmp_path))
    monkeypatch.setattr(video_clipper, "CLIP_DIR", video_clipper.CLIP_DIR)
    plain = {**_timeline((0, 50), (50, 100)), "rate": "25/1", "length": 100}
    grey = apply_op(plain, {"type": "color", "look": "mono", "clip": 2})
    colors = caption_plan.colors_of(tmp_path, video, grey)
    first = video_clipper.render_timeline(video, plain, output_name="plain.mp4")
    second = video_clipper.render_timeline(video, grey, output_name="grey.mp4", colors=colors)
    assert numpy.abs(_frame(first, 20) - _frame(second, 20)).mean() < 0.5
    after = _frame(second, 70)
    assert (after.max(axis=2) - after.min(axis=2)).mean() < 3
    assert numpy.abs(_frame(first, 49) - _frame(second, 49)).mean() < 0.5


def _wait(client, answer):
    for _ in range(400):
        job = client.get(f"/api/jobs/{answer.json()['job_id']}").json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.05)
    raise AssertionError("The job did not end.")


@pytest.fixture
def client(video, tmp_path):
    app = server.create_app(data_dir=tmp_path / "data", vector_dir=tmp_path / "vector_db")
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        result = {"title": "T", "segments": [{"start": 0.1, "end": 3.5, "text": "Hello to you"}]}
        timeline = {**_timeline((0, 50), (50, 100)), "rate": "25/1", "length": 100}
        store = client.app.state.store
        client.url = f"/api/projects/{store.create_project('T', video, result, timeline)}"
        yield client


def test_the_window_shows_the_own_video_in_every_look(client, monkeypatch):
    monkeypatch.setattr(caption_plan, "_STUDIED", {})
    url = f"{client.url}/color-options"
    first = client.post(url, json={"at": 60, "strength": 75})
    assert first.status_code == 202 and _wait(client, first)["status"] == "done"
    found = client.post(url, json={"at": 60, "strength": 75}).json()
    assert [one["look"] for one in found["looks"]] == list(color.LOOKS)
    assert found["clip"] == 2 and found["before"].startswith("data:image/jpeg;base64,")
    assert client.post(url, json={"at": 60, "strength": 500}).status_code == 422
    assert client.post(url, json={"at": -1}).status_code == 422


def test_the_player_gets_tables_and_undo_takes_them_away(client):
    assert client.post(f"{client.url}/color-plan", json={}).json() == {"plan": None}
    op = {"type": "color", "look": "moody", "strength": 80}
    revision = client.get(client.url).json()["revision"]
    saved = client.post(f"{client.url}/edits", json={"revision": revision, "op": op}).json()
    assert saved["timeline"]["color"]["look"] == "moody" and saved["undo_label"] == "Color"
    answer = client.post(f"{client.url}/color-plan", json={})
    if answer.status_code == 202:
        assert _wait(client, answer)["status"] == "done"
        answer = client.post(f"{client.url}/color-plan", json={})
    plan = answer.json()["plan"]
    assert plan["tables"] and plan["cameras"][0]["table"] == 0
    assert client.post(f"{client.url}/undo").json()["timeline"].get("color") is None


def test_the_chat_can_cut_and_color_in_one_sentence(client):
    body = {"request": "make it vertical and make it black and white"}
    job = _wait(client, client.post(f"{client.url}/edit-request", json=body))
    assert job["status"] == "done", job
    changes = client.get(client.url).json()["proposal"]["changes"]
    assert [change["op"]["type"] for change in changes] == ["set", "color"]


def test_what_is_measured_is_saved_with_the_pictures(video, tmp_path):
    timeline = {**_timeline((0, 50)), "rate": "25/1", "length": 100}
    looks = vision.look_at_pieces(video, timeline, {})
    caption_plan.write_looks(tmp_path, video, "25/1", looks)
    again = caption_plan.read_looks(tmp_path, video, "25/1")
    assert set(again) == set(looks)
    for name in ("colors", "tones", "skin"):
        assert numpy.array_equal(again[0][name], looks[0][name])


def test_a_grey_wall_is_warm_and_not_olive():
    plan = _plan(_looks(), "warm", 75)
    red, green, blue = color.apply(numpy.uint8([[[100, 100, 100]]]), color.table(plan[0]))[0, 0]
    assert red > green > blue and red - green >= 4 and red - blue < 20


def _room(seed=0, **more):
    """Two cameras: looks for the first 60 and the next 60 pictures."""
    first = _looks(skin=(200, 146, 122))
    second = _looks(shift=3, **more)
    for one in second.values():
        one["cut"] = one["camera"] = 60
    return first | {number + 60: one for number, one in second.items()}


@pytest.mark.parametrize("look", [look for look in COLOR_LOOKS if look != "clean"])
def test_one_wall_has_one_color_in_all_cameras(look):
    # The second camera sees a person whose skin takes less of a look, and it is a little darker.
    looks = _room(skin=(238, 176, 150), change=lambda light: light * 0.9)
    plan = _plan(looks, look, 75, _timeline((0, 120)))
    assert len(plan) == 2 and plan[0]["amount"] == plan[1]["amount"] == 0.75
    grey = numpy.uint8([[[100, 100, 100], [150, 150, 150]]])
    first, second = (color.apply(grey, color.table(one)).astype(int) for one in plan)
    assert abs(first - second).max() <= 2


def test_two_places_are_not_two_cameras_of_one_room():
    fix = {"tint": (0.0, 0.0), "black": 0.0, "white": 1.0, "middle": 1.0, "color": 1.0}
    room = color.lab_of(numpy.uint8(COLORS * 40))
    beach = color.lab_of(numpy.uint8([(90, 170, 220), (230, 210, 160), (40, 120, 60)] * 100))
    one, other = color._palette(room, fix), color._palette(beach, fix)
    assert color._alike(one, one) > 0.99 and color._alike(one, other) < color.ONE_ROOM


def test_a_very_yellow_video_gets_better_in_the_second_round():
    looks = _looks(lambda light: light * [1.45, 1, 0.42])
    fix = _plan(looks)[0]["fix"]
    assert "too yellow" in fix["why"] and fix["tint"][1] > 0.03
    assert numpy.hypot(*fix["tint"]) <= color.MOST_TINT + 1e-9


def test_nearly_the_same_light_gets_nearly_the_same_repair():
    """Two parts of one phone video were 0.79 and 0.78 light. One was made 13% lighter, one was not."""
    whites = []
    for part in numpy.linspace(0.45, 0.95, 51):
        looks = _looks(lambda light, part=part: light * part)
        whites.append(_plan(looks)[0]["fix"]["white"])
    assert min(whites) < 0.85 and max(whites) == 1.0
    assert max(abs(a - b) for a, b in zip(whites, whites[1:], strict=False)) < 0.06
