"""Shot finding and the pictures given to the model."""

import json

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
