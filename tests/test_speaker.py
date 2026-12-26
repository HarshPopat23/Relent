"""Who is speaking, and where people look."""

from fractions import Fraction

import numpy
import pytest

from core import saliency, speaker, vision
from core.timeline import apply_op, new_timeline
from utils.ffmpeg import run_ffmpeg

EXPECTED = [
    17.77,
    21.79,
    12.56,
    6.59,
    0.56,
    -6.43,
    -12.48,
    -18.49,
    -22.58,
    -24.74,
    -23.97,
    -21.66,
    -17.78,
]


def test_sound_features_are_those_the_model_learned_with():
    seconds = numpy.arange(16000) / 16000
    wave = (numpy.sin(2 * numpy.pi * 220 * seconds) * 8000).astype(numpy.int16)
    values = speaker.sound_features(wave)
    # From python_speech_features.mfcc(wave, 16000, numcep=13, winlen=0.025, winstep=0.010).
    assert values.shape == (99, 13)
    assert values[50] == pytest.approx(EXPECTED, abs=0.02)


def test_the_speaker_model_gives_one_score_for_each_picture():
    faces = numpy.full((60, 112, 112), 110, numpy.uint8)
    for pictures, expected in ((60, 60), (26, 26), (1, 0)):
        assert len(speaker.talking(faces[:pictures], numpy.zeros((240, 13)))) == expected
    # The sound can be a little shorter than the picture.
    assert len(speaker.talking(faces, numpy.zeros((199, 13)))) == 49


def test_a_turn_needs_more_than_one_yes():
    left = numpy.array([2, 2, 2, 2, 2, 2, -3, -3, -3, -3, -3, -3], float)
    assert speaker.turns(numpy.array([left, -left])) == [(0, 0), (6, 1)]
    nod = numpy.array([2, 2, 2, 2, 2, -1, 2, 2, 2, 2], float)
    assert speaker.turns(numpy.array([nod, numpy.zeros(10)])) == [(0, 0)]


def two_people(seconds):
    return [numpy.zeros((180, 320, 3), numpy.uint8) for _ in range(seconds * speaker.FPS)]


def faces(picture):
    return [(40, 40, 80, 90), (240, 40, 276, 86)]


def test_the_crop_goes_to_the_person_who_speaks(monkeypatch):
    # The left face is bigger, but the right person speaks. Later they change.
    def talking(cut, sound):
        talking.calls += 1
        right = numpy.repeat([3.0] * 5 + [-3.0] * 5, speaker.FPS)
        return right if talking.calls == 2 else -right

    talking.calls = 0
    monkeypatch.setattr(speaker, "talking", talking)
    samples = numpy.zeros(16000 * 10, numpy.int16)
    found = speaker.follow(lambda: two_people(10), samples, faces)
    assert [second for second, _ in found] == [0, 5]
    assert [center for _, center in found] == pytest.approx([258 / 320, 60 / 320])

    monkeypatch.setattr(speaker, "talking", lambda cut, sound: numpy.full(250, -2.0))
    assert speaker.follow(lambda: two_people(10), samples, faces) is None
    assert (
        speaker.follow(lambda: two_people(2), samples, lambda picture: faces(picture)[:1]) is None
    )


def test_the_speaker_is_only_needed_when_people_do_not_fit():
    assert vision._apart([(0.2, 0.3), (0.7, 0.8)], 0.32)
    assert not vision._apart([(0.2, 0.3), (0.32, 0.42)], 0.32)
    assert not vision._apart([(0.2, 0.4), (0.8, 0.85)], 0.32)
    assert not vision._apart([], 0.32)


def test_a_problem_with_the_speaker_model_does_not_stop_the_render(monkeypatch):
    monkeypatch.setattr(speaker, "read_sound", lambda *args: 1 / 0)
    assert vision._follow_speaker("no.mp4", 0, 2, (320, 180)) is None


def test_without_a_face_the_crop_goes_where_people_look():
    picture = numpy.full((180, 320, 3), 90, numpy.uint8)
    picture[60:120, 250:300] = (0, 0, 255)
    profile = saliency.columns(picture)
    assert profile.sum() == pytest.approx(1, abs=1e-4)
    assert saliency.best_place([profile], 0.32) > 0.65
    flat = numpy.ones(416) / 416
    assert saliency.best_place([flat], 0.32) == saliency.best_place([], 0.32) == 0.5


def make_video(path, picture, seconds):
    run_ffmpeg(
        [
            *["-f", "lavfi", "-i", f"{picture}:s=640x360:r=30:d={seconds}"],
            *["-f", "lavfi", "-i", f"sine=220:d={seconds}", "-shortest"],
            *["-filter_complex", "[0:v]drawbox=x=520:y=120:w=80:h=110:c=red:t=fill[v]"],
            *["-map", "[v]", "-map", "1:a", "-pix_fmt", "yuv420p", str(path)],
        ],
        "x",
    )


def vertical(seconds):
    timeline = new_timeline(Fraction(30), seconds)
    return apply_op(timeline, {"type": "set", "shape": "vertical"})


def test_follow_faces_uses_the_speaker_inside_one_shot(monkeypatch, tmp_path):
    video = tmp_path / "v.mp4"
    make_video(video, "color=c=gray", 8)
    # In pictures 800 wide: two people who do not fit into the crop. The left face is bigger.
    monkeypatch.setattr(
        vision, "_faces", lambda picture: [(80, 100, 180, 220), (600, 100, 690, 210)]
    )
    calls = []

    def talking(cut, sound):
        assert cut.shape == (200, 112, 112) and abs(len(sound) - 800) <= 2
        calls.append(cut)
        right = numpy.repeat([3.0] * 4 + [-3.0] * 4, speaker.FPS)
        return right if len(calls) == 2 else -right

    monkeypatch.setattr(speaker, "talking", talking)
    steps = vision.follow_faces(str(video), vertical(8))[0]
    assert [first for first, _ in steps] == [0, 120]
    assert [center for _, center in steps] == pytest.approx([645 / 800, 130 / 800], abs=0.001)

    # When the model is not sure, the bigger face stays, as before.
    monkeypatch.setattr(speaker, "talking", lambda cut, sound: numpy.full(200, -1.0))
    assert vision.follow_faces(str(video), vertical(8))[0] == [(0, 0.1625)]


def test_follow_faces_without_faces_and_with_the_real_models(monkeypatch, tmp_path):
    video = tmp_path / "v.mp4"
    make_video(video, "color=c=gray", 3)
    steps = vision.follow_faces(str(video), vertical(3))[0]
    assert len(steps) == 1 and steps[0][1] > 0.65

    # Two "faces" that are only gray boxes: nobody speaks, and nothing breaks.
    monkeypatch.setattr(
        vision, "_faces", lambda picture: [(80, 100, 180, 220), (600, 100, 690, 210)]
    )
    found = vision._follow_speaker(str(video), 0, 3, (800, 450))
    assert found is None or all(0 <= center <= 1 for _, center in found)
