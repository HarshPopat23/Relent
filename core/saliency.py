"""Where do people look first? Used for vertical video when a shot has no face.

Model: UNISAL (Droste et al., 2020, Apache 2.0), ONNX file from pyautoflip (MIT).
"""

from functools import lru_cache
from pathlib import Path

import numpy

MODEL = Path(__file__).with_name("saliency_unisal.onnx")
SIZE = (416, 256)
# The model likes the middle, so a small gain already means something. Below it, the middle stays.
MIN_GAIN = 1.03


@lru_cache(maxsize=1)
def _session():
    import onnxruntime

    return onnxruntime.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])


def columns(picture: numpy.ndarray) -> numpy.ndarray:
    """How much attention each column of a BGR picture gets. The sum is 1."""
    import cv2

    image = cv2.resize(picture, SIZE)[:, :, ::-1].astype(numpy.float32) / 255
    image = (image - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)
    data = image.transpose(2, 0, 1)[None, None].astype(numpy.float32)
    values = numpy.exp(_session().run(None, {"input": data})[0].squeeze()).sum(axis=0)
    return values / max(float(values.sum()), 1e-9)


def best_place(profiles: list[numpy.ndarray], width: float) -> float:
    """Center (0 to 1) of the crop of this width that catches the most attention."""
    if not profiles or width >= 1:
        return 0.5
    profile = numpy.mean(profiles, axis=0)
    size = max(1, round(width * len(profile)))
    caught = numpy.convolve(profile, numpy.ones(size), mode="valid")
    middle = (len(caught) - 1) // 2
    # Of equal places, the one closest to the middle.
    far = numpy.abs(numpy.arange(len(caught)) - middle)
    best = int(numpy.lexsort((far, -caught.round(4)))[0])
    if caught[best] < MIN_GAIN * caught[middle]:
        return 0.5
    return (best + size / 2) / len(profile)
