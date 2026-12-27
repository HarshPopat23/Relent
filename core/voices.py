"""Who says each line? Voices are compared, so the check can tell the host from the guest.

Model: CAM++ (3D-Speaker, Apache 2.0), changed to ONNX. It runs on this computer. It gives every
voice a list of numbers. The result is only "Speaker 1", "Speaker 2" and never a real name.
"""

from functools import lru_cache
from pathlib import Path

import numpy

MODEL = Path(__file__).with_name("voice_campplus.onnx")
SOUND_RATE = 16000
# A shorter line, such as "Yeah.", does not have enough voice to start a new speaker.
SURE_SECONDS = 1.5
SHORTEST_SECONDS = 0.5
LONGEST_SECONDS = 6.0
# Two groups of lines are the same person when their voices are at least this much alike.
SAME_VOICE = 0.56
# A short line must be this much closer to one speaker than to the next one.
CLEARLY = 0.08
AT_LEAST_ALIKE = 0.4
# Someone who speaks less than this is not a speaker of the conversation.
MIN_SPEAKER_SECONDS = 6.0
MIN_SPEAKER_PART = 0.02
MAX_COMPARED = 700


@lru_cache(maxsize=1)
def _session():
    import onnxruntime

    return onnxruntime.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])


@lru_cache(maxsize=1)
def _tables() -> tuple[numpy.ndarray, numpy.ndarray]:
    """The window and the 80 mel filters of Kaldi, which the model was trained with."""
    window = (0.5 - 0.5 * numpy.cos(2 * numpy.pi * numpy.arange(400) / 399)) ** 0.85

    def mel(hertz):
        return 1127 * numpy.log(1 + hertz / 700)

    edges = numpy.linspace(mel(20.0), mel(SOUND_RATE / 2), 82)
    bins = mel(numpy.arange(256) * SOUND_RATE / 512)
    up = (bins - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    down = (edges[2:, None] - bins) / (edges[2:] - edges[1:-1])[:, None]
    return window, numpy.maximum(0, numpy.minimum(up, down))


def features(samples: numpy.ndarray) -> numpy.ndarray:
    """80 loudness values for each hundredth of a second, without the average of the recording."""
    window, filters = _tables()
    signal = samples.astype(numpy.float64)
    if len(signal) < 400:
        signal = numpy.pad(signal, (0, 400 - len(signal)))
    frames = numpy.lib.stride_tricks.sliding_window_view(signal, 400)[::160]
    frames = frames - frames.mean(axis=1, keepdims=True)
    before = numpy.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
    power = numpy.abs(numpy.fft.rfft((frames - 0.97 * before) * window, 512)[:, :256]) ** 2
    values = numpy.log(numpy.maximum(power @ filters.T, 1.0))
    return (values - values.mean(axis=0)).astype(numpy.float32)


def voice(samples: numpy.ndarray) -> numpy.ndarray:
    found = _session().run(None, {"sound": features(samples)[None]})[0][0]
    return found / max(float(numpy.linalg.norm(found)), 1e-9)


def _groups(voices: numpy.ndarray) -> list[list[int]]:
    """Join the two most similar groups again and again, until no two are alike enough."""
    alike = voices @ voices.T
    numpy.fill_diagonal(alike, -2)
    groups = [[number] for number in range(len(voices))]
    sizes = numpy.ones(len(voices))
    while len(voices) > 1:
        a, b = divmod(int(alike.argmax()), len(voices))
        if alike[a, b] < SAME_VOICE:
            break
        joined = (alike[a] * sizes[a] + alike[b] * sizes[b]) / (sizes[a] + sizes[b])
        alike[a], alike[:, a] = joined, joined
        alike[b], alike[:, b], alike[a, a] = -2, -2, -2
        sizes[a] += sizes[b]
        groups[a] += groups[b]
        groups[b] = []
    return [group for group in groups if group]


def speakers(lines: list[dict], read, report=lambda part: None) -> list[int | None]:
    """The speaker of each line, counted from 0 in the order they speak. None when it is not clear.

    read(start, seconds) gives the sound at 16,000 samples for each second.
    """
    voices: dict[int, numpy.ndarray] = {}
    long = {n: line["end"] - line["start"] for n, line in enumerate(lines)}
    for number, line in enumerate(lines):
        if long[number] < SHORTEST_SECONDS:
            continue
        length = min(long[number], LONGEST_SECONDS)
        sound = read(line["start"] + (long[number] - length) / 2, length)
        if len(sound) >= SHORTEST_SECONDS * SOUND_RATE * 0.8:
            voices[number] = voice(sound)
        if number % 20 == 0:
            report(number / len(lines))
    sure = sorted((n for n in voices if long[n] >= SURE_SECONDS), key=lambda n: -long[n])
    sure = sure[:MAX_COMPARED]
    if not sure:
        return [None] * len(lines)
    groups = [[sure[i] for i in group] for group in _groups(numpy.stack([voices[n] for n in sure]))]
    total = sum(long[n] for n in sure)
    needed = max(min(MIN_SPEAKER_SECONDS, total / 4), MIN_SPEAKER_PART * total)
    people = [group for group in groups if sum(long[n] for n in group) >= needed]
    if not people:
        return [None] * len(lines)
    centers = numpy.stack([sum(voices[n] * long[n] for n in group) for group in people])
    centers /= numpy.linalg.norm(centers, axis=1, keepdims=True)
    known = {n: who for who, group in enumerate(people) for n in group}
    found: list[int | None] = []
    for number in range(len(lines)):
        who = known.get(number)
        if who is None and number in voices:
            likely = centers @ voices[number]
            order = numpy.argsort(-likely)
            clear = len(order) == 1 or likely[order[0]] - likely[order[1]] >= CLEARLY
            if clear and likely[order[0]] >= AT_LEAST_ALIKE:
                who = int(order[0])
        found.append(who)
    names = {
        who: place for place, who in enumerate(dict.fromkeys(w for w in found if w is not None))
    }
    return [None if who is None else names[who] for who in found]


def in_video(path: str, lines: list[dict], report=lambda part: None) -> list[int | None]:
    """The speaker of each line of a video or sound file."""
    from core.speaker import read_sound

    # 10 minutes at a time. The sound of a long video does not have to be in memory at once.
    block: dict = {"start": 0.0, "end": -1.0, "sound": numpy.zeros(0, numpy.int16)}

    def read(start: float, seconds: float) -> numpy.ndarray:
        if start < block["start"] or start + seconds > block["end"]:
            block.update(
                start=start, end=start + 600, sound=read_sound(path, start, 600 + LONGEST_SECONDS)
            )
        first = int((start - block["start"]) * SOUND_RATE)
        return block["sound"][first : first + int(seconds * SOUND_RATE)]

    return speakers(lines, read, report)
