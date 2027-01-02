"""Color of the edit: first repair the picture of each camera, then give all of them one look.

Nothing here is a guess. For each camera the real colors are measured: how light the picture is, which
color its grey things have, and which color the skin has. What is fine stays as it is. Then the
result is measured again. When a look makes skin unnatural or loses detail in the light or dark
parts, it gets weaker for this camera until it does not.

All of it becomes one table of colors (a "LUT") for each camera. The finished video (FFmpeg) and the
player (frontend/src/color.js) use the same table, so they show the same. Captions are drawn after it, so
their colors never change. Skin gets its hue corrected, but never a "right" lightness: that is how
somebody looks, not a mistake.
"""

import math
from fractions import Fraction
from functools import lru_cache

LOOKS = ("clean", "warm", "cinema", "bright", "moody", "mono")
NAMES = {
    "clean": "Clean",
    "warm": "Warm",
    "cinema": "Cinema",
    "bright": "Bright",
    "moody": "Moody",
    "mono": "Black and white",
}
STRENGTH = 75
# Points of the table along each side. The values between them are mixed.
POINTS = 33
# Hue of skin in degrees (OKLab) in good videos, measured on light and dark skin.
SKIN_HUE = (8.0, 66.0)
# How yellow and how red skin is, as a part of its lightness. Outside of the first two numbers it can have
# a tint, outside of SKIN_WRONG it always has one. Skin that is less red than SKIN_RED can be too green.
SKIN_YELLOW, SKIN_WRONG, SKIN_RED = (0.028, 0.062), (0.015, 0.1), 0.085
# What is skin in the table: around these hues, not grey and not a strong color.
SKIN_MIDDLE, SKIN_WIDE = 38.0, 36.0
# The result may change the hue of real skin by this many degrees, its color by these parts, and
# this part of the picture may become pure white, black or a full color.
MOST_HUE, SKIN_COLOR, MOST_LOST = 9.0, (0.7, 1.35), 0.006
# The strongest repair of a tint, as a part of the color space.
MOST_TINT = 0.062
NO_HDR = "Colors do not work with HDR video yet. Use a normal (SDR) video, or turn the color off."
# Two shots show the same camera when their small pictures differ less than this.
SAME_CAMERA = 0.055
# The middle of the light of two cameras in one room differs less than this.
SAME_ROOM = 0.15
# And so much of their pictures has the same colors: 0.76 and more in podcasts, 0.72 and less in
# different videos.
ONE_ROOM = 0.75
# The player gets smaller tables when there are more cameras than this.
MOST_TABLES = 24
# So many pictures of one camera are measured.
MOST_PICTURES = 40


def settings_of(timeline: dict, clip: dict) -> dict | None:
    """The color of this piece: its own, or that of the whole edit. None without color."""
    return clip["color"] if "color" in clip else timeline.get("color")


def used(timeline: dict) -> bool:
    return any(settings_of(timeline, clip) for clip in timeline["clips"])


# --- Colors as the eye sees them -----------------------------------------------------------------

_TO_LMS = (
    (0.4122214708, 0.5363325363, 0.0514459929),
    (0.2119034982, 0.6806995451, 0.1073969566),
    (0.0883024619, 0.2817188376, 0.6299787005),
)
_TO_LAB = (
    (0.2104542553, 0.7936177850, -0.0040720468),
    (1.9779984951, -2.4285922050, 0.4505937099),
    (0.0259040371, 0.4072426305, -0.4331466736),
)


def _matrices() -> tuple:
    import numpy

    lms, lab = numpy.array(_TO_LMS), numpy.array(_TO_LAB)
    return lms, lab, numpy.linalg.inv(lms), numpy.linalg.inv(lab)


def to_light(rgb):
    """Values of a video (0 to 1) as amounts of light."""
    import numpy

    return numpy.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def from_light(light):
    import numpy

    light = numpy.clip(light, 0, None)
    return numpy.where(light <= 0.0031308, light * 12.92, 1.055 * light ** (1 / 2.4) - 0.055)


def to_lab(light):
    """OKLab: how light, from green to red, from blue to yellow. Same steps look the same."""
    import numpy

    lms, lab, *_ = _matrices()
    return numpy.cbrt(light @ lms.T) @ lab.T


def from_lab(values):
    *_, lms, lab = _matrices()
    return (values @ lab.T) ** 3 @ lms.T


def lab_of(pixels):
    """OKLab of 8-bit RGB pixels."""
    import numpy

    return to_lab(to_light(numpy.asarray(pixels, dtype=float) / 255))


def hue_of(a, b):
    import numpy

    return numpy.degrees(numpy.arctan2(b, a))


def _fit(values):
    """Colors that a screen can show: too strong ones get weaker, and keep their hue and light."""
    import numpy

    values = values.copy()
    values[:, 0] = numpy.clip(values[:, 0], 0, 1)
    light = from_lab(values)
    bad = ((light < -1e-4) | (light > 1 + 1e-4)).any(axis=1)
    if bad.any():
        part = values[bad]
        low, high = numpy.zeros(len(part)), numpy.ones(len(part))
        for _ in range(12):
            middle = (low + high) / 2
            test = from_lab(part * numpy.stack([numpy.ones_like(middle), middle, middle], axis=1))
            fits = ((test >= -1e-4) & (test <= 1 + 1e-4)).all(axis=1)
            low, high = numpy.where(fits, middle, low), numpy.where(fits, high, middle)
        part[:, 1:] *= low[:, None]
        light[bad] = from_lab(part)
    return numpy.clip(light, 0, 1)


# --- What one picture shows ----------------------------------------------------------------------

SMALL = (40, 24)
SHARES = (0.5, 1, 2, 5, 25, 50, 75, 95, 98, 99, 99.5)
SKIN_SIDE = 6


@lru_cache(maxsize=1)
def _from_601():
    """Makes RGB that was read with the colors of bt601 into what bt709 means."""
    import numpy

    def to_rgb(red, blue):
        green = 1 - red - blue
        return numpy.linalg.inv(
            [
                [red, green, blue],
                [-red / (2 - 2 * blue), -green / (2 - 2 * blue), 0.5],
                [0.5, -green / (2 - 2 * red), -blue / (2 - 2 * red)],
            ]
        )

    return to_rgb(0.2126, 0.0722) @ numpy.linalg.inv(to_rgb(0.299, 0.114))


def measure(picture, faces, wrong: bool = False) -> dict:
    """The colors of one picture (BGR), for vision.look_at_pieces: small, and only what is needed.

    wrong: FFmpeg used bt601 for a video with bt709.
    """
    import cv2
    import numpy

    def true_colors(part):
        part = part[:, :, ::-1]
        if wrong:
            part = numpy.clip(numpy.rint(part @ _from_601().T), 0, 255).astype(numpy.uint8)
        return numpy.ascontiguousarray(part)

    small = true_colors(cv2.resize(picture, SMALL, interpolation=cv2.INTER_AREA))
    some = lab_of(true_colors(picture[2::6, 2::6]).reshape(-1, 3))[:, 0]
    skin = numpy.zeros((SKIN_SIDE, SKIN_SIDE, 3), numpy.uint8)
    if faces:
        left, top, right, bottom = faces[0]
        wide, high = right - left, bottom - top
        # Cheeks and nose. Hair, eyes and a beard are mostly outside.
        x0, x1 = round(left + 0.2 * wide), round(right - 0.2 * wide)
        y0, y1 = round(top + 0.42 * high), round(top + 0.74 * high)
        part = picture[max(0, y0) : max(0, y1), max(0, x0) : max(0, x1)]
        if part.shape[0] >= SKIN_SIDE and part.shape[1] >= SKIN_SIDE:
            size = (SKIN_SIDE, SKIN_SIDE)
            skin = true_colors(cv2.resize(part, size, interpolation=cv2.INTER_AREA))
    return {
        "colors": small,
        "tones": numpy.percentile(some, SHARES).astype(numpy.float32),
        "skin": skin,
    }


# --- Cameras -------------------------------------------------------------------------------------


def cameras(timeline: dict, looks: dict[int, dict]) -> list[dict]:
    """The cameras of this edit: [{"spans": [(first frame, end)], "looks": [...]}], longest first.

    A podcast goes from one camera to another and back. Every time the same camera is seen, it gets
    the same colors, so nothing flickers.
    """
    import numpy

    rate = Fraction(timeline["rate"])
    every = max(1, round(rate / 3))
    found: list[dict] = []
    for clip in timeline["clips"]:
        first = -(-clip["in"] // every) * every
        numbers = [n for n in range(first, max(clip["out"], first + 1), every) if n in looks]
        cuts = {looks[n].get("camera", looks[n]["cut"]) for n in numbers}
        edges = [clip["in"], *sorted(c for c in cuts if clip["in"] < c < clip["out"]), clip["out"]]
        for start, end in zip(edges, edges[1:], strict=False):
            here = [looks[n] for n in numbers if start <= n < end and "colors" in looks[n]]
            if not here:
                # Shorter than the time between two looks: the nearest one.
                near = min(numbers, key=lambda n: abs(n - start), default=None)
                here = [looks[near]] if near is not None and "colors" in looks[near] else []
            if not here:
                continue
            picture = numpy.median(
                [lab_of(one["colors"]) for one in here[:: 1 + len(here) // 12]], 0
            )
            same = min(found, key=lambda one: _differ(one["picture"], picture), default=None)
            if same is None or _differ(same["picture"], picture) > SAME_CAMERA:
                same = {"picture": picture, "spans": [], "looks": []}
                found.append(same)
            same["spans"].append((start, end))
            same["looks"] += here
    return sorted(found, key=lambda one: -sum(end - start for start, end in one["spans"]))


def _differ(one, other) -> float:
    """How much two small pictures differ. A person who moves changes only a part of the picture."""
    import numpy

    far = numpy.sqrt(((one - other) ** 2).sum(axis=-1))
    return float(numpy.median(far) + 0.5 * far.mean())


def facts(looks: list[dict]) -> dict:
    """What is measured of one camera."""
    import numpy

    tones = numpy.median([one["tones"] for one in looks], axis=0)
    pixels = lab_of(
        numpy.concatenate([one["colors"].reshape(-1, 3) for one in looks[::2] or looks])
    )
    faces = [one["skin"].reshape(-1, 3) for one in looks if one["skin"].any()]
    skin = None
    if len(faces) >= max(1, 0.2 * len(looks)):
        skin = lab_of(numpy.concatenate(faces))
        # Without hair, glasses, a beard and lips.
        middle = numpy.median(skin, axis=0)
        far = numpy.abs(skin - middle).sum(axis=1)
        skin = skin[far <= numpy.percentile(far, 60)]
    return {
        "tones": dict(zip(SHARES, map(float, tones), strict=True)),
        "pixels": pixels,
        "skin": skin,
    }


def _skin_color(skin) -> tuple[float, float, float]:
    """(light, hue in degrees, strength of the color) of real skin."""
    import numpy

    light, a, b = numpy.median(skin, axis=0)
    return float(light), float(hue_of(a, b)), float(math.hypot(a, b))


# --- Repair --------------------------------------------------------------------------------------


def _tint(pixels, skin, first: bool) -> tuple[tuple[float, float], tuple[float, float] | None]:
    """The tint of this camera, and what its grey things look like (None when there are not enough).

    Grey and white things should be grey, but a blue room is not a mistake. So the skin must have the
    same tint too. Without a face, only a large and clear tint counts. first: nothing is repaired yet.
    """
    import numpy

    chroma = numpy.hypot(pixels[:, 1], pixels[:, 2])
    grey = pixels[(chroma < 0.075) & (pixels[:, 0] > 0.3) & (pixels[:, 0] < 0.985)]
    share, tint = len(grey) / len(pixels), numpy.zeros(2)
    if share >= 0.08:
        weight = grey[:, 0] * (0.095 - numpy.hypot(grey[:, 1], grey[:, 2]))
        tint = (grey[:, 1:] * weight[:, None]).sum(axis=0) / weight.sum()
    red, yellow = map(float, tint)
    some = (red, yellow) if share >= 0.25 else None
    if skin is None:
        if share >= 0.4 and math.hypot(red, yellow) > 0.03:
            # Lamps are yellow, blue or a little green. Red is mostly a wall or a curtain.
            return (0.5 * min(red, 0.0), 0.5 * yellow), some
        return (0.0, 0.0), some
    # How red and how yellow this skin is for its lightness. That is alike for light and dark skin.
    skin_red, skin_yellow = (float(part) for part in numpy.median(skin / skin[:, :1], axis=0)[1:])
    light = float(numpy.median(skin[:, 0]))
    # In deep shade the sky makes skin blue, and the rest of the picture is right.
    clear = light > 0.3
    usual = sum(SKIN_YELLOW) / 2
    if some and yellow > 0.014 and skin_yellow > SKIN_YELLOW[1]:
        return (0.3 * max(red, 0.0), 0.9 * yellow), some
    if clear and some and yellow < -0.009 and skin_yellow < SKIN_YELLOW[0]:
        return (0.5 * min(red, 0.0), 0.9 * yellow), some
    if clear and some and red < -0.012 and skin_red < SKIN_RED:
        return (0.9 * red, 0.5 * max(yellow, 0.0)), some
    if (
        first
        and light > 0.25
        and not SKIN_WRONG[0] < skin_yellow < SKIN_WRONG[1]
        and (clear or not some)
    ):
        # Nothing is grey here, but this is not a color that skin has.
        return (0.0, 0.7 * light * (skin_yellow - usual)), some
    return (0.0, 0.0), some


def repair(known: dict) -> dict:
    """What must change in this camera: tint, black, white, middle and color. And the reasons."""
    import numpy

    tones, pixels, skin = known["tones"], known["pixels"], known["skin"]
    fix = {"tint": (0.0, 0.0), "black": 0.0, "white": 1.0, "middle": 1.0, "color": 1.0, "why": []}
    chroma = numpy.hypot(pixels[:, 1], pixels[:, 2])

    # Repair, measure again, and repair what is left. In a very yellow picture the grey things are so yellow
    # that the first time only the least yellow ones are found.
    for turn in range(2):
        now = {**fix, "why": []}
        after = _repaired(pixels, now), None if skin is None else _repaired(skin, now)
        (a, b), grey = _tint(*after, turn == 0)
        if not turn:
            # For match().
            known["grey"] = grey
        if turn and a * fix["tint"][0] + b * fix["tint"][1] <= 0:
            break
        total = fix["tint"][0] + a, fix["tint"][1] + b
        size = math.hypot(*total)
        if math.hypot(a, b) < 0.006:
            break
        less = min(1, MOST_TINT / size)
        fix["tint"] = (total[0] * less, total[1] * less)
        if less < 1:
            break
    if any(fix["tint"]):
        fix["why"].append(_tint_name(*fix["tint"]))

    # The light. Only the whole picture decides, never how light a face is.
    dark, low, middle, high, top = tones[1], tones[5], tones[50], tones[95], tones[99]
    # A dark studio with one lamp is a choice. A picture where everything is dark is a mistake.
    on_purpose = min(1.0, max(0.0, (0.5 - middle / max(top, 0.1)) / 0.2))
    if top < 0.8 and high < 0.76:
        # No hard border: two parts of a video that are nearly equally light get nearly the same repair.
        part = min(1.0, (0.8 - top) / 0.04, (0.76 - high) / 0.04)
        fix["white"] = max(0.62, 1 + part * (top / 0.9 - 1) * (1 - 0.8 * on_purpose))
        if fix["white"] < 0.97:
            fix["why"].append("too dark" if fix["white"] < 0.88 else "a little dark")
        else:
            fix["white"] = 1.0
    elif middle > 0.84 and low > 0.55 and skin is not None and _skin_color(skin)[0] > 0.8:
        fix["middle"] = min(1.5, math.log(0.76) / math.log(min(0.97, middle)))
        fix["why"].append("too bright")
    strong = float(numpy.percentile(chroma, 80))
    flat = top - dark < 0.68 and middle < 0.8
    if dark > 0.24 and flat and (skin is not None or strong < 0.03):
        fix["black"] = min(0.3, 0.75 * (dark - 0.05))
        fix["white"] = max(0.8, top / 0.93) if top < 0.93 else 1.0
        fix["why"] = [why for why in fix["why"] if "dark" not in why] + ["grey and flat"]
        if skin is not None and _skin_color(skin)[2] < 0.045:
            fix["color"] = min(1.35, 0.055 / max(_skin_color(skin)[2], 0.02))
            fix["why"].append("pale colors")
    if skin is not None and _skin_color(skin)[2] > 0.14 and strong > 0.15:
        fix["color"] = 0.85
        fix["why"].append("too strong colors")
    return fix


def _tint_name(a: float, b: float) -> str:
    if abs(b) >= abs(a):
        return "too yellow" if b > 0 else "too blue"
    return "too red" if a > 0 else "too green"


def match(every: list[dict], fixes: list[dict]) -> None:
    """Bring the cameras closer together: their skin gets nearly the same hue, and a similar color.

    Lightness is not matched. Two people do not have the same skin, and a far camera is not wrong.
    """

    # A sheet of paper or a product in the same light as the person: the same tint is wrong there too.
    tinted = [
        (known["seen"], fix["tint"])
        for known, fix in zip(every, fixes, strict=True)
        if known["skin"] is not None and any(fix["tint"])
    ]
    for known, fix in zip(every, fixes, strict=True):
        if tinted and known["skin"] is None and known["grey"]:
            a, b = max(tinted)[1]
            alike = (known["grey"][0] * a + known["grey"][1] * b) / (a * a + b * b)
            if alike > 0.5:
                if not any(fix["tint"]):
                    fix["why"].append(_tint_name(a, b))
                fix["tint"] = (a, b)
    rooms: list[tuple] = []
    for known, fix in zip(every, fixes, strict=True):
        if known["skin"] is None:
            continue
        skin, colors = _skin_color(_repaired(known["skin"], fix)), _palette(known["pixels"], fix)
        one = fix, skin, known["seen"]
        # Two places of a trip are not two cameras of one room. Their light can be different.
        room = next((room for first, room in rooms if _alike(first, colors) >= ONE_ROOM), None)
        if room is None:
            rooms.append((colors, [one]))
        else:
            room.append(one)
    for _, room in rooms:
        if len(room) > 1:
            _match_room(room)
            # Nearly the same repair of the light: take one, so that a wall has the same light everywhere.
            whites = [fix["white"] for fix, _, _ in room]
            if max(whites) - min(whites) < 0.15:
                for fix, _, _ in room:
                    fix["white"] = max(whites)
                    if fix["white"] >= 0.97:
                        fix["why"] = [why for why in fix["why"] if "dark" not in why]


def _palette(pixels, fix: dict):
    """How often each color is in the picture, after the repair."""
    import numpy

    places = numpy.rint(_repaired(pixels, fix) * (6, 40, 40) + (0, 15, 15)).astype(int)
    count = numpy.zeros((9, 33, 33))
    light, a, b = numpy.clip(places, 0, (6, 30, 30)).T + 1
    numpy.add.at(count, (light, a, b), 1)
    for axis in range(3):
        # A color also counts a little for the ones beside it.
        sides = numpy.roll(count, 1, axis) + numpy.roll(count, -1, axis)
        count = 0.5 * count + 0.25 * sides
    return count / count.sum()


def _alike(one, other) -> float:
    """From 0 to 1: how much of two pictures has the same colors."""
    import numpy

    return float(numpy.minimum(one, other).sum())


def _match_room(room: list[tuple]) -> None:
    """room: (repair, skin, how long it is seen) of each camera with a face. Changes the repairs."""
    import numpy

    # The hue in the middle, counted by how long each camera is seen.
    half, total, hue = sum(one[2] for one in room) / 2, 0, 0.0
    for _, skin, seen in sorted(room, key=lambda one: one[1][1]):
        hue, total = skin[1], total + seen
        if total >= half:
            break
    for fix, (_, here, strong), _ in room:
        away = here - hue
        if abs(away) < 4:
            continue
        # Half of the way, and never more than a little.
        turn = math.radians(max(-7.0, min(7.0, 0.5 * away)))
        angle = math.radians(here)
        move = numpy.array(
            [
                strong * (math.cos(angle) - math.cos(angle - turn)),
                strong * (math.sin(angle) - math.sin(angle - turn)),
            ]
        )
        fix["tint"] = (fix["tint"][0] + float(move[0]), fix["tint"][1] + float(move[1]))
        fix["why"].append("matched to the other cameras")


def _repaired(values, fix: dict):
    """OKLab colors after the repair."""
    import numpy

    light = from_lab(values)
    a, b = fix["tint"]
    if a or b:
        # Like another lamp: each of red, green and blue gets a little more or less light.
        cast = from_lab(numpy.array([[0.78, a, b]]))[0]
        plain = from_lab(numpy.array([[0.78, 0.0, 0.0]]))[0]
        gains = plain / numpy.clip(cast, 0.05, None)
        gains /= gains @ numpy.array([0.2126, 0.7152, 0.0722])
        light = light * gains
    was = values[:, 0]
    values = to_lab(numpy.clip(light, 0, None))
    if a or b:
        # A white that was too light for the camera lost its tint. Without this it would get another.
        values[:, 1:] *= numpy.clip((1.02 - was) / 0.06, 0, 1)[:, None]
    old = values[:, 0].copy()
    new = (old - fix["black"]) / (fix["white"] - fix["black"])
    if fix["black"]:
        # Dark details do not disappear, they only get darker.
        soft = 0.06
        new = numpy.where(new < soft, soft * numpy.exp((new - soft) / soft), new)
        new -= (
            soft * math.exp(-fix["black"] / (fix["white"] - fix["black"]) / soft - 1) * (new < soft)
        )
    if fix["white"] < 1:
        # Nor do light ones: near white it gets slower.
        knee = 0.88
        new = numpy.where(new > knee, 1 - (1 - knee) * numpy.exp(-(new - knee) / (1 - knee)), new)
    new = numpy.clip(new, 0, 1) ** fix["middle"]
    values[:, 0] = new
    # Lighter parts need more color to look the same.
    grow = numpy.clip((new + 0.1) / (old + 0.1), 0.6, 1.5) ** 0.8
    values[:, 1:] *= (fix["color"] * grow)[:, None]
    return values


# --- Looks ---------------------------------------------------------------------------------------


def skin_share(values):
    """How much each color can be skin, from 0 to 1."""
    import numpy

    light, a, b = values.T
    chroma = numpy.hypot(a, b)
    away = numpy.abs((hue_of(a, b) - SKIN_MIDDLE + 180) % 360 - 180)
    near = numpy.clip(1.6 * (1 - away / SKIN_WIDE), 0, 1)
    some = numpy.clip((chroma - 0.015) / 0.025, 0, 1) * numpy.clip((0.19 - chroma) / 0.05, 0, 1)
    return near * some * numpy.clip((light - 0.12) / 0.15, 0, 1)


def _contrast(light, amount: float, pivot: float, deep: float = 1.0):
    """More difference in the middle. Black stays black and white stays white.

    deep: how much the dark half gets. In a dark room it is less, or the details there are gone.
    """
    import numpy

    below = pivot * (light / pivot) ** (1 + amount * deep)
    above = 1 - (1 - pivot) * (numpy.clip(1 - light, 0, 1) / (1 - pivot)) ** (1 + amount)
    return numpy.where(light < pivot, below, above)


def _look(values, name: str, pivot: float, deep: float):
    """OKLab colors in this look, at full strength."""
    import numpy

    light, a, b = (column.copy() for column in values.T)
    skin = skin_share(values)
    # Where the picture is dark and where it is light, from 0 to 1. Never pure black or white.
    dark = numpy.clip(1 - light / 0.62, 0, 1) * numpy.clip(light / 0.16, 0, 1)
    bright = numpy.clip((light - 0.45) / 0.4, 0, 1) * numpy.clip((1 - light) / 0.06, 0.3, 1)
    chroma = numpy.hypot(a, b)

    def more_color(amount: float, on_skin: float):
        # Pale colors get more than strong ones. That is what "vibrance" means.
        pale = numpy.clip(1 - chroma / 0.22, 0, 1)
        part = amount * (1 - skin) + on_skin * skin
        return 1 + part * (0.35 + 0.65 * pale) if amount > 0 else 1 + part

    if name == "warm":
        light = _contrast(light, 0.1, pivot, deep) + 0.014 * numpy.sin(math.pi * light)
        # Colors that are warm already get more. Cool ones get a little quieter.
        sunny = numpy.cos(numpy.radians(hue_of(a, b) - 55))
        grow = 1 + (0.1 + 0.16 * sunny) * (1 - 0.7 * skin) * numpy.clip(1 - chroma / 0.24, 0.2, 1)
        a, b = a * grow, b * grow
        # Yellow on a dark grey wall is olive. So grey gets little, and what is light gets more.
        grey = numpy.exp(-((chroma / 0.035) ** 2))
        part = numpy.clip(light / 0.5, 0, 1) * (1 - 0.72 * skin)
        part *= (1 - 0.5 * grey) * (0.75 + 0.5 * bright)
        a, b = a + 0.013 * part, b + 0.021 * part
    elif name == "cinema":
        light = _contrast(light, 0.3, pivot, deep)
        # Blue and green go to one blue-green, other colors get a little quieter.
        hue = hue_of(a, b)
        cool = numpy.clip(1 - numpy.abs((hue - 215 + 180) % 360 - 180) / 75, 0, 1)
        turn = numpy.radians(numpy.clip((hue - 215 + 180) % 360 - 180, -45, 45)) * -0.6 * cool
        a, b = a * numpy.cos(turn) - b * numpy.sin(turn), a * numpy.sin(turn) + b * numpy.cos(turn)
        quiet = 1 - 0.16 * (1 - skin) * (1 - cool)
        a, b = a * quiet, b * quiet
        shade = dark * (1 - 0.88 * skin)
        a, b = a - 0.034 * shade, b - 0.03 * shade
        warm = bright * (1 - 0.65 * skin)
        a, b = a + 0.005 * warm, b + 0.016 * warm
    elif name == "bright":
        light = light + 0.1 * numpy.sin(math.pi * light) * (1 - 0.45 * light)
        light = _contrast(light, 0.06, 0.6)
        grow = more_color(0.28, 0.08)
        a, b = a * grow, b * grow
        b = b - 0.004 * bright * (1 - skin)
    elif name == "moody":
        light = _contrast(light, 0.36, pivot, deep)
        light -= 0.07 * numpy.sin(math.pi * light) * (0.3 + 0.7 * deep)
        quiet = more_color(-0.38, -0.12)
        a, b = a * quiet, b * quiet
        shade = (0.3 + 0.7 * dark) * (1 - 0.85 * skin) * numpy.clip(light / 0.16, 0, 1)
        a, b = a - 0.007 * shade, b - 0.019 * shade
    elif name == "mono":
        # Like film behind a yellow filter: skin is light, a blue sky is dark.
        light = light + 0.35 * a * (0.5 + 0.5 * skin) + 0.18 * b
        light = _contrast(numpy.clip(light, 0, 1), 0.2, pivot, deep)
        a, b = a * 0, b * 0
    return numpy.stack([numpy.clip(light, 0, 1), a, b], axis=1)


def _extra(values, warmth: int, light: int):
    """What the user wants on top: warmer or cooler, lighter or darker. From -50 to 50."""
    import numpy

    if not warmth and not light:
        return values
    values = values.copy()
    inside = numpy.sin(math.pi * numpy.clip(values[:, 0], 0, 1))
    values[:, 0] = numpy.clip(values[:, 0] + 0.16 * light / 50 * inside, 0, 1)
    values[:, 1] += 0.008 * warmth / 50 * (0.3 + 0.7 * inside)
    values[:, 2] += 0.035 * warmth / 50 * (0.3 + 0.7 * inside)
    return values


def _graded(values, fix: dict, settings: dict, amount: float, calm: float = 0, hold: float = 0):
    """OKLab colors with everything. amount: how much of the look, from 0 to 1.

    calm: how much the look leaves skin alone. hold: how much it leaves the lightest and the darkest
    parts alone. Both from 0 to 1.
    """
    import numpy

    fixed = _repaired(values, fix)
    name = settings["look"]
    if name != "clean":
        looked = _look(fixed, name, fix.get("pivot", 0.5), fix.get("deep", 1.0))
        change = amount * (looked - fixed)
        if calm:
            change *= (1 - calm * skin_share(fixed))[:, None]
        if hold:
            # The strongest of red, green and blue: at its end, a light or full color loses its details.
            most = from_light(_fit(fixed)).max(axis=1)
            full, dark = numpy.clip((most - 0.8) / 0.15, 0, 1), numpy.clip((0.2 - most) / 0.1, 0, 1)
            change *= (1 - hold * full)[:, None]
            change[:, 0] *= 1 - hold * dark
        fixed = fixed + change
        if name == "mono":
            # There is no "half" black and white. The strength only changes the light.
            fixed[:, 1:] = 0
    return _extra(fixed, settings.get("warmth", 0), settings.get("light", 0))


def _check(known: dict, fix: dict, settings: dict, *how: float) -> str:
    """What is wrong with the result on the real pictures, or "" when it is good. how: see _graded."""
    import numpy

    before, pixels = _repaired(known["pixels"], fix), known["pixels"]
    after = _graded(pixels, fix, settings, *how)

    old, new = (from_light(_fit(values)).max(axis=1) for values in (before, after))
    lost = (new > 0.996) & (old < 0.975) | (new < 0.012) & (old > 0.04)

    if settings["look"] != "mono" and known["skin"] is not None:
        was = _skin_color(_repaired(known["skin"], fix))
        now = _skin_color(_graded(known["skin"], fix, {**settings, "warmth": 0, "light": 0}, *how))
        away = abs((now[1] - was[1] + 180) % 360 - 180)
        low, high = SKIN_HUE
        outside = max(low - now[1], now[1] - high, 0) > max(low - was[1], was[1] - high, 0) + 1
        if away > MOST_HUE or outside:
            return "hue of the skin"
        if not SKIN_COLOR[0] <= now[2] / max(was[2], 0.01) <= SKIN_COLOR[1]:
            return "color of the skin"
    if lost.mean() > MOST_LOST:
        return "details"
    return "" if numpy.isfinite(after).all() else "numbers"


def study(timeline: dict, looks: dict[int, dict]) -> list[dict]:
    """Every camera of this edit with what it needs: [{"spans", "known", "fix"}]. Without a look yet."""
    everything = cameras(timeline, looks)
    known = []
    for camera in everything:
        seen = sum(end - start for start, end in camera["spans"])
        # So many pictures are enough, also in a long video.
        some = camera["looks"][:: 1 + len(camera["looks"]) // MOST_PICTURES]
        known.append({**facts(some), "seen": seen})
    fixes = [repair(one) for one in known]
    match(known, fixes)
    rooms: list[tuple] = []
    for one, fix in zip(known, fixes, strict=True):
        # The middle of this picture: a dark room gets its contrast at a darker place.
        middle = float(_repaired_light(one["tones"][50], fix))
        colors = _palette(one["pixels"], fix)
        # Cameras that are about equally light, or that show the same room, get the same contrast.
        # The longest one comes first.
        room = next(
            (
                room
                for light, first, room in rooms
                if abs(light - middle) < SAME_ROOM or _alike(first, colors) >= ONE_ROOM
            ),
            None,
        )
        if room is None:
            # In steps, so that cameras that are nearly the same share one table.
            room = {
                "pivot": round(20 * min(0.6, max(0.35, 0.5 * middle + 0.25))) / 20,
                "deep": round(10 * min(1.0, max(0.25, (middle - 0.1) / 0.4))) / 10,
            }
            rooms.append((middle, colors, room))
        fix |= room
    return [
        {"spans": camera["spans"], "known": one, "fix": fix}
        for camera, one, fix in zip(everything, known, fixes, strict=True)
    ]


def settle(camera: dict, settings: dict) -> dict:
    """The colors of one camera with these settings: {"fix", "amount", "calm", "hold", "settings"}.

    The strength is the same in every camera. Otherwise one wall would have two colors in a podcast.
    Where skin would suffer, only skin gets less of the look, and where light or dark details would get
    lost, only those. When that is not enough, the whole look gets weaker.
    """
    fix, amount = camera["fix"], settings["strength"] / 100
    if settings["look"] == "clean":
        return {
            "fix": _weaker(fix, amount),
            "amount": 0.0,
            "calm": 0,
            "hold": 0,
            "settings": settings,
        }
    calm = hold = 0.0
    while amount > 0.1:
        wrong = _check(camera["known"], fix, settings, amount, calm, hold)
        if "skin" in wrong and calm < 1:
            calm = min(1.0, calm + 0.2)
        elif wrong == "details" and hold < 1:
            hold = min(1.0, hold + 0.2)
        elif wrong:
            amount *= 0.88
        else:
            break
    numbers = {"amount": round(amount, 3), "calm": round(calm, 1), "hold": round(hold, 1)}
    return {"fix": fix, **numbers, "settings": settings}


def plan(timeline: dict, studied: list[dict]) -> list[dict]:
    """The colors of this edit: [{"spans", "fix", "amount", "settings"}], for each camera and setting.

    spans: (first frame, end) in the source video. studied: the result of study().
    """
    groups: dict[str, tuple] = {}
    for clip in timeline["clips"]:
        settings = settings_of(timeline, clip)
        if settings:
            groups.setdefault(repr(sorted(settings.items())), (settings, []))[1].append(clip)
    result = []
    for settings, clips in groups.values():
        for camera in studied:
            spans = {
                (max(start, clip["in"]), min(end, clip["out"]))
                for start, end in camera["spans"]
                for clip in clips
                if max(start, clip["in"]) < min(end, clip["out"])
            }
            if spans:
                result.append({"spans": sorted(spans), **settle(camera, settings)})
    return result


def _repaired_light(light: float, fix: dict) -> float:
    import numpy

    return _repaired(numpy.array([[light, 0.0, 0.0]]), {**fix, "tint": (0.0, 0.0)})[0, 0]


def _weaker(fix: dict, amount: float) -> dict:
    """Only a part of a repair."""
    a, b = fix["tint"]
    return {
        **fix,
        "tint": (a * amount, b * amount),
        "black": fix["black"] * amount,
        "white": 1 + (fix["white"] - 1) * amount,
        "middle": 1 + (fix["middle"] - 1) * amount,
        "color": 1 + (fix["color"] - 1) * amount,
    }


def nothing(one: dict) -> bool:
    """True when this camera stays exactly as it is: "clean", and nothing was wrong."""
    fix, settings = one["fix"], one["settings"]
    extra = settings.get("warmth") or settings.get("light")
    plain = not any(fix["tint"]) and not fix["black"]
    plain = plain and fix["white"] == fix["middle"] == fix["color"] == 1
    return plain and not one["amount"] and not extra and settings["look"] != "mono"


# --- The table -----------------------------------------------------------------------------------


@lru_cache(maxsize=2)
def _grid(points: int = POINTS):
    """Every color of the table, red first."""
    import numpy

    line = numpy.linspace(0, 1, points)
    blue, green, red = numpy.meshgrid(line, line, line, indexing="ij")
    return numpy.stack([red, green, blue], axis=-1).reshape(-1, 3)


def table(one: dict, points: int = POINTS):
    """The new color (0 to 1) for each color of the grid."""
    values = to_lab(to_light(_grid(points)))
    return from_light(
        _fit(_graded(values, one["fix"], one["settings"], one["amount"], one["calm"], one["hold"]))
    )


def write_cube(colors, path: str) -> None:
    """Write a table as a .cube file. DaVinci Resolve and Premiere can read it too."""
    import numpy

    with open(path, "w", encoding="ascii", newline="\n") as file:
        file.write(f"LUT_3D_SIZE {POINTS}\n")
        numpy.savetxt(file, colors, fmt="%.5f")


def filters(plan: list[dict], first: int, end: int, name, info: dict) -> str:
    """The filters for one piece of the video, from frame first to end. "" when nothing changes.

    name(number): the path of the table of this camera. info: see media_info, how the video writes its
    colors. They go back to the same, so captions that are drawn later do not change.
    """
    parts = []
    for number, one in enumerate(plan):
        if nothing(one):
            continue
        spans = [
            f"between(n,{max(start, first) - first},{min(stop, end) - first - 1})"
            for start, stop in one["spans"]
            if max(start, first) < min(stop, end)
        ]
        if spans:
            when = f":enable='{'+'.join(spans)}'"
            parts.append(f",lut3d=file={name(number)}:interp=tetrahedral{when}")
    if not parts:
        return ""
    matrix = info["matrix"]
    to_rgb = f",scale=in_color_matrix={matrix}:flags=bicubic+accurate_rnd+full_chroma_int"
    size = "pc" if info["full"] else "tv"
    back = f",scale=out_color_matrix={matrix}:out_range={size}:flags=bicubic+accurate_rnd"
    told = "" if info["told"] else ",setparams=range=unknown:colorspace=unknown"
    return f"{to_rgb},format=gbrp10le{''.join(parts)}{back},format=yuv420p{told}"


def for_player(plan: list[dict]) -> dict:
    """The plan with its tables as text, for frontend/src/color.js. Equal tables come only once."""
    import base64

    import numpy

    shown, tables, places = [], [], {}
    # A table of 17 points is enough for the eye when there are very many.
    points = POINTS if len(plan) <= MOST_TABLES else 17
    for one in plan:
        place = None
        if not nothing(one):
            key = repr([one[name] for name in ("fix", "amount", "calm", "hold", "settings")])
            if key not in places:
                places[key] = len(tables)
                values = numpy.rint(table(one, points) * 255).astype(numpy.uint8)
                tables.append(base64.b64encode(values.tobytes()).decode("ascii"))
            place = places[key]
        shown.append({"spans": one["spans"], "table": place})
    return {"points": points, "tables": tables, "cameras": shown}


def apply(picture, colors):
    """One picture (8-bit RGB) with these colors, for a small preview."""
    import numpy

    values = picture.reshape(-1, 3).astype(float) / 255 * (POINTS - 1)
    low = numpy.minimum(values.astype(int), POINTS - 2)
    part = values - low
    result = numpy.zeros_like(values)
    for corner in range(8):
        step = numpy.array([corner & 1, corner >> 1 & 1, corner >> 2 & 1])
        place = low + step
        weight = numpy.where(step, part, 1 - part).prod(axis=1)
        index = place[:, 0] + POINTS * (place[:, 1] + POINTS * place[:, 2])
        result += colors[index] * weight[:, None]
    return numpy.clip(numpy.rint(result * 255), 0, 255).astype(numpy.uint8).reshape(picture.shape)
