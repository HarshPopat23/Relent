"""Who says each line? The voices here are lists of numbers, and one test uses the real model."""

import numpy

from core import voices


def lines_of(*seconds):
    lines, at = [], 0.0
    for length in seconds:
        lines.append({"start": at, "end": at + length, "text": "x"})
        at += length + 1
    return lines


def test_the_host_and_the_guest_get_different_numbers(monkeypatch):
    order = [1, 1, 0, 1, 0, 0, 1, 0]
    lines = lines_of(4, 5, 4, 0.8, 5, 0.3, 4, 0.7)
    people = numpy.eye(4)[:2] * 0.8 + 0.1
    rng = numpy.random.default_rng(1)

    def voice(sound):
        found = people[int(sound[0])] + rng.normal(0, 0.03, 4)
        return found / numpy.linalg.norm(found)

    monkeypatch.setattr(voices, "voice", voice)

    def read(start, seconds):
        who = next(
            w for w, line in zip(order, lines, strict=False) if line["start"] <= start < line["end"]
        )
        return numpy.full(int(seconds * voices.SOUND_RATE), who, numpy.int16)

    # The first one who speaks is number 0. A very short line has no number.
    assert voices.speakers(lines, read) == [0, 0, 1, 0, 1, None, 0, 1]
    assert voices.speakers(lines_of(0.2, 0.3), read) == [None, None]


def test_the_model_gives_one_direction_for_one_sound():
    rng = numpy.random.default_rng(2)
    time = numpy.arange(3 * voices.SOUND_RATE) / voices.SOUND_RATE

    def buzz(pitch):
        waves = sum(numpy.sin(2 * numpy.pi * pitch * n * time) / n for n in range(1, 20))
        return (waves * 3000 + rng.normal(0, 60, len(time))).astype(numpy.int16)

    low, again, high = (voices.voice(buzz(pitch)) for pitch in (110, 110, 230))
    assert low.shape == (192,) and abs(numpy.linalg.norm(low) - 1) < 1e-5
    assert low @ again > low @ high
    assert voices.features(numpy.zeros(100, numpy.int16)).shape == (1, 80)
