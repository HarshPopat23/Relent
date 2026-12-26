"""Who is speaking? A small model compares the lips of each face with the sound.

Model: LR-ASD (Liao et al., 2025, MIT), trained on AVA-ActiveSpeaker, changed to ONNX.
The sound features must be the same as in the training, so they follow python_speech_features.
"""

import subprocess
from functools import lru_cache
from pathlib import Path

import numpy

from utils.ffmpeg import ffmpeg_path

MODEL = Path(__file__).with_name("speaker_lr_asd_ava.onnx")
FPS = 25
SOUND_RATE = 16000
# The model hears a face in its context, so the scores of several window lengths are averaged.
WINDOWS = (2, 4)
# Another person must be the likelier speaker for this long before the picture changes.
MIN_TURN_SECONDS = 2


@lru_cache(maxsize=1)
def _session():
    import onnxruntime

    return onnxruntime.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])


def read_sound(video_path: str, start: float, seconds: float) -> numpy.ndarray:
    command = [ffmpeg_path(), "-v", "error", "-nostdin", "-ss", f"{start:.6f}", "-i", video_path]
    command += [
        "-t",
        f"{seconds:.6f}",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(SOUND_RATE),
        "-f",
        "s16le",
        "-",
    ]
    return numpy.frombuffer(subprocess.run(command, capture_output=True).stdout, numpy.int16)


@lru_cache(maxsize=1)
def _tables() -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """Mel filters, cosine transform and lifter for 26 filters and 13 values."""
    top = 2595 * numpy.log10(1 + SOUND_RATE / 2 / 700)
    hertz = 700 * (10 ** (numpy.linspace(0, top, 28) / 2595) - 1)
    edges = numpy.floor(513 * hertz / SOUND_RATE)
    filters = numpy.zeros((26, 257))
    for j in range(26):
        low, middle, high = edges[j : j + 3]
        for i in range(int(low), int(middle)):
            filters[j, i] = (i - low) / (middle - low)
        for i in range(int(middle), int(high)):
            filters[j, i] = (high - i) / (high - middle)
    n, k = numpy.arange(26), numpy.arange(13)[:, None]
    cosine = numpy.cos(numpy.pi * k * (2 * n + 1) / 52) * numpy.sqrt(2 / 26)
    cosine[0] /= numpy.sqrt(2)
    return filters, cosine, 1 + 11 * numpy.sin(numpy.pi * numpy.arange(13) / 22)


def sound_features(samples: numpy.ndarray) -> numpy.ndarray:
    """13 MFCC values for each hundredth of a second."""
    filters, cosine, lifter = _tables()
    signal = samples.astype(numpy.float64)
    if len(signal) < 400:
        signal = numpy.pad(signal, (0, 400 - len(signal)))
    signal = numpy.append(signal[0], signal[1:] - 0.97 * signal[:-1])
    count = 1 + -(-(len(signal) - 400) // 160)
    signal = numpy.pad(signal, (0, (count - 1) * 160 + 400 - len(signal)))
    frames = numpy.lib.stride_tricks.sliding_window_view(signal, 400)[::160]
    power = numpy.abs(numpy.fft.rfft(frames, 512)) ** 2 / 512
    tiny = numpy.finfo(float).eps
    energy = power.sum(axis=1)
    bands = power @ filters.T
    values = numpy.log(numpy.where(bands == 0, tiny, bands)) @ cosine.T * lifter
    values[:, 0] = numpy.log(numpy.where(energy == 0, tiny, energy))
    return values.astype(numpy.float32)


def talking(faces: numpy.ndarray, sound: numpy.ndarray) -> numpy.ndarray:
    """One score for each picture. Above zero: this face is speaking.

    faces: (pictures, 112, 112) in gray, 25 for each second. sound: sound_features of the same time.
    """
    count = min(len(faces), len(sound) // 4)
    if count < 2:
        return numpy.zeros(0)
    totals = []
    for seconds in WINDOWS:
        size, scores = seconds * FPS, []
        for first in range(0, count, size):
            # A window of only one picture is too short for the model.
            last = count if count - first - size < 2 else first + size
            if first >= last or len(scores) >= count:
                break
            scores.append(
                _session().run(
                    None,
                    {
                        "sound": sound[None, first * 4 : last * 4].astype(numpy.float32),
                        "faces": faces[None, first:last].astype(numpy.float32),
                    },
                )[0]
            )
            if last == count:
                break
        totals.append(numpy.concatenate(scores))
    return numpy.mean(totals, axis=0)


def turns(scores: numpy.ndarray) -> list[tuple[int, int]]:
    """(first second, person) for each turn. scores: (people, seconds)."""
    people, length = scores.shape
    # Listen to the second before and after too. One "yes" of the listener is not a turn.
    padded = numpy.pad(scores, ((0, 0), (1, 1)), mode="edge")
    smooth = (padded[:, :-2] + padded[:, 1:-1] + padded[:, 2:]) / 3
    likely = smooth.argmax(axis=0)
    first = likely[: max(1, min(length, MIN_TURN_SECONDS + 1))]
    found = [(0, int(numpy.bincount(first, minlength=people).argmax()))]
    for second in range(1, length):
        ahead = likely[second : second + MIN_TURN_SECONDS]
        new = int(ahead[0])
        if new != found[-1][1] and len(ahead) == MIN_TURN_SECONDS and (ahead == new).all():
            if second - found[-1][0] >= MIN_TURN_SECONDS or len(found) == 1:
                found.append((second, new))
    return found


def _people_in(pictures, find_faces) -> tuple[list[numpy.ndarray], int, int]:
    """The people who stay in the picture, the number of pictures and their width.

    For each person: (x, y, half size) in pixels for every picture.
    """
    tracks: list[list[tuple[int, numpy.ndarray]]] = []
    count = width = 0
    for number, picture in enumerate(pictures):
        count, width = number + 1, picture.shape[1]
        if number % 5:
            continue
        for x0, y0, x1, y1 in find_faces(picture):
            face = numpy.array([(x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) / 2])
            near = [t for t in tracks if numpy.hypot(*(t[-1][1][:2] - face[:2])) < 2 * face[2]]
            if not near:
                tracks.append([(number, face)])
            elif near[0][-1][0] < number:
                near[0].append((number, face))
    everywhere = numpy.arange(count)
    people = [
        numpy.stack(
            [
                numpy.interp(everywhere, [n for n, _ in track], [f[value] for _, f in track])
                for value in range(3)
            ],
            axis=1,
        )
        for track in tracks
        if len(track) >= 0.4 * count / 5
    ]
    return people, count, width


def _cut_face(gray: numpy.ndarray, x: float, y: float, half: float) -> numpy.ndarray:
    """The face in the size and place that the model was trained with."""
    import cv2

    room = int(half * 1.8) + 2
    gray = cv2.copyMakeBorder(gray, room, room, room, room, cv2.BORDER_CONSTANT, value=110)
    x, y = x + room, y + room
    face = gray[int(y - half) : int(y + half * 1.8), int(x - half * 1.4) : int(x + half * 1.4)]
    return cv2.resize(face, (224, 224))[56:168, 56:168]


def follow(read_pictures, samples: numpy.ndarray, find_faces) -> list[tuple[int, float]] | None:
    """Where the speaker is: [(second, center from 0 to 1)], or None when it is not clear.

    read_pictures: gives the pictures, 25 for each second. It is called twice, because all the
    pictures of a long shot do not fit into memory. samples: the sound of the same time.
    """
    import cv2

    people, count, width = _people_in(read_pictures(), find_faces)
    if len(people) < 2 or count < FPS:
        return None
    faces = numpy.zeros((len(people), count, 112, 112), numpy.uint8)
    for number, picture in zip(range(count), read_pictures(), strict=False):
        gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
        for who, places in enumerate(people):
            faces[who, number] = _cut_face(gray, *places[number])
    sound = sound_features(samples)
    scores = [talking(face, sound) for face in faces]
    seconds = min(map(len, scores)) // FPS
    if not seconds:
        return None
    table = numpy.array([s[: seconds * FPS].reshape(seconds, FPS).mean(axis=1) for s in scores])
    # Nobody seems to speak, for example with a voice over the picture.
    if table.max(axis=0).mean() <= 0:
        return None
    found = turns(table)
    ends = [second for second, _ in found[1:]] + [seconds]
    return [
        (second, float(numpy.median(people[who][second * FPS : end * FPS, 0]) / width))
        for (second, who), end in zip(found, ends, strict=True)
    ]
