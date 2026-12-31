"""The caption style "big and small": white words of two sizes, some above the face, some below it.

Three steps, and no AI model: split the speech into short phrases, give every word a size and a
place that keeps the face free, and write it as an ASS file that FFmpeg draws on the video.
"""

import math
import re
import shutil
from functools import lru_cache
from pathlib import Path

FONT_FILE = Path(__file__).with_name("fonts") / "InterDisplay-SemiBold.otf"
FONT_NAME = "Inter Display SemiBold"
# Letters stand closer together than usual, as a part of their size.
TRACKING = -0.045
MAX_WORDS, MAX_LETTERS = 8, 34
# A phrase stays a little after its last word, and never disappears for a short pause.
HOLD_SECONDS, SHORT_PAUSE = 0.5, 0.7
SHORTEST_PHRASE = 0.7

# Size of small and big words, and the widest line, as a part of the short side of the picture.
SIZES = {"tall": (0.118, 0.235, 0.86), "even": (0.1, 0.19, 0.84), "wide": (0.088, 0.175, 1.0)}
# Left and right, top, and bottom edge that stay free. Apps draw their buttons over a tall video.
EDGES = {"tall": (0.06, 0.065, 0.8), "even": (0.06, 0.07, 0.92), "wide": (0.05, 0.07, 0.92)}

# Words that say little alone. They stay small, and a phrase does not end with one of them.
SMALL_WORDS = frozenset(
    "a an the and or but nor so if then than that this these those of to in on at by for from with "
    "as is are was were be been being am i i'm i've i'd i'll you you're you've you'll your he he's "
    "she she's it it's its we we're we've our they they're they've their them him her his me my us "
    "do does did don't doesn't didn't have has had can could will would shall should may might must "
    "not no just very really too also there there's here what which who whom whose when where how "
    "why while because about into onto over under out up down off all any some each because's "
    "gonna wanna gotta kind sort like okay ok yeah well oh um uh".split()
)
# Ordinary words that are seldom the point of a sentence. They get the big size only without a rival.
WEAK_WORDS = frozenset(
    "having being going getting get got go goes make makes making made put puts say says said saying "
    "let lets let's take takes taking want wants need needs think know see look come comes thing "
    "things something anything lot lots way literally actually basically probably maybe even still "
    "only much many more most every first then now again already always other another one".split()
)
# A phrase must not end with these: the next word belongs to them.
OPEN_WORDS = frozenset(
    "a an the and or but nor so if than of to in on at by for from with as is are was were be am "
    "i i'm i've i'd i'll you're you've you'll your he's she's it's its we're we've our they're "
    "they've their my his her this these those that very really just not do does did don't doesn't "
    "didn't have has had can can't could will won't would should may might must because into about "
    "who which when where how why while every each no any some more most".split()
)


def _plain(word: str) -> str:
    return re.sub(r"[^\w']", "", word.replace("\u2019", "'")).lower().strip("'")


def tidy(words: list[dict]) -> list[dict]:
    """Remember where sentences end, then drop the dots and commas and the big first letters.

    A name keeps its big letter: only a word that is also written small, or that is known as an
    ordinary small word, loses it.
    """
    written = {word["text"].strip(".,;:!?\"'()") for word in words}
    done = []
    for word in words:
        text = word["text"].replace("--", "\u2014").strip()
        stop = 2 if re.search(r"[.!?\u2026][\"'\u201d)]*$", text) else 0
        stop = stop or (1 if re.search(r"[,;:\u2014][\"'\u201d)]*$", text) else 0)
        text = re.sub(r"[.,;:\u2014]+([\"'\u201d)]*)$", r"\1", text)
        text = re.sub(r"^\"", "\u201c", text)
        text = re.sub(r"\"$", "\u201d", text).replace("'", "\u2019")
        bare = text.strip("\u201c\u201d()!?")
        plain = _plain(bare)
        if bare[1:] == bare[1:].lower() and not re.match(r"i(\u2019|$)", bare.lower()):
            if plain in SMALL_WORDS or bare.lower().replace("\u2019", "'") in written:
                text = text.lower()
        if re.search(r"\w", text):
            done.append({**word, "text": text, "stop": stop})
        elif done:
            done[-1]["stop"] = max(stop, done[-1]["stop"])
    return done


def _phrase_cost(words: list[dict], first: int, last: int) -> float:
    """How bad words[first:last] would be as one phrase. Less is better."""
    part = words[first:last]
    count, letters = len(part), len(" ".join(word["text"] for word in part))
    if count > 1 and (count > MAX_WORDS or letters > MAX_LETTERS):
        return math.inf
    ends = last == len(words)
    until = part[-1]["end"] if ends else words[last]["start"]
    seconds = until - part[0]["start"]
    cost = 0.3 * (count - 5) ** 2 + (2 if count == 1 else 0)
    cost += 6 * max(0, 1 - seconds) + 2 * max(0, seconds - 3.2)
    for word, after in zip(part, part[1:], strict=False):
        cost += 4 * word["stop"] + (4 if after["start"] - word["end"] > 0.6 else 0)
    if not ends:
        cost += 5 if _plain(part[-1]["text"]) in OPEN_WORDS else 0
        if count > 1 and _plain(part[-2]["text"]) in {"a", "an", "the", "this", "that"}:
            # "a big" waits for its noun, but "the team and" may end at "team".
            cost += 0 if _plain(words[last]["text"]) in SMALL_WORDS or part[-1]["stop"] else 2.5
        cost -= 2 if part[-1]["stop"] or words[last]["start"] - part[-1]["end"] > 0.35 else 0
        # A new part of the sentence often starts with a small word: "and", "of", "to".
        cost -= 1 if _plain(words[last]["text"]) in OPEN_WORDS else 0
    return cost


def phrases(words: list[dict]) -> list[dict]:
    """Split the speech into phrases of about five words, where a speaker would also breathe."""
    found, rest = [], tidy(words)
    while rest:
        # One line of the transcript, or one sentence, is never mixed with the next one.
        size = 1
        while (
            size < len(rest)
            and rest[size]["line"] == rest[0]["line"]
            and rest[size - 1]["stop"] < 2
        ):
            size += 1
        run, rest = rest[:size], rest[size:]
        best: list[tuple[float, int]] = [(0.0, 0)]
        for last in range(1, len(run) + 1):
            best.append(
                min(
                    (best[first][0] + _phrase_cost(run, first, last), first)
                    for first in range(max(0, last - MAX_WORDS), last)
                )
            )
        cuts, last = [], len(run)
        while last:
            cuts.append((best[last][1], last))
            last = best[last][1]
        found += [{"words": run[first:last]} for first, last in reversed(cuts)]
    # Two lines can overlap a little. Every word still gets its own moment, one after the other.
    last = -1.0
    for phrase in found:
        for number, word in enumerate(phrase["words"]):
            word["start"] = max(word["start"], last + (0.05 if number else 0.2))
            word["end"] = max(word["end"], word["start"])
            last = word["start"]
    for number, phrase in enumerate(found):
        after = found[number + 1] if number + 1 < len(found) else None
        said = phrase["words"]
        phrase["start"], end = said[0]["start"], max(word["end"] for word in said)
        phrase["end"] = max(end + HOLD_SECONDS, phrase["start"] + SHORTEST_PHRASE)
        if after:
            begins = after["words"][0]["start"]
            phrase["end"] = begins if begins - end < SHORT_PAUSE else min(phrase["end"], begins)
    return [phrase for phrase in found if phrase["end"] - phrase["start"] > 0.01]


def _weight(word: dict, last: bool) -> float:
    """How much a word matters. A long word, a number, a name and the last word count more."""
    text = word["text"]
    plain = _plain(text)
    weight = min(len(plain), 9) * 0.5 + (1.5 if last else 0)
    weight += 4 if re.search(r"\d", text) else 0
    weight += 2 if text.strip("\u201c(")[:1].isupper() and plain not in SMALL_WORDS else 0
    return weight - (6 if plain in SMALL_WORDS else 3 if plain in WEAK_WORDS else 0)


def _rows(words: list[dict]) -> list[tuple[bool, list[dict]]]:
    """Give the words rows: (is big, words). The word that matters most is in the big row."""
    if not words:
        return []
    weights = [_weight(word, word is words[-1]) for word in words]
    # Of two equal words, the later one: people stress the end of a sentence.
    first = max(range(len(words)), key=lambda number: (weights[number], number))
    last = first + 1

    def letters(start: int, stop: int) -> int:
        return len(" ".join(word["text"] for word in words[start:stop]))

    # A short word that is left alone goes into the big row: "phones out", not "phones" and "out".
    if last == len(words) - 1 and letters(first, len(words)) <= 11:
        last += 1
    if first == 1 and last == len(words) and letters(0, last) <= 7:
        first = 0
    rows = []
    for start, stop in ((0, first), (last, len(words))):
        part = words[start:stop]
        if letters(start, stop) > 18 and len(part) > 2:
            half = min(
                range(1, len(part)),
                key=lambda cut: abs(letters(start, start + cut) - letters(start + cut, stop)),
            )
            rows.append([(False, part[:half]), (False, part[half:])])
        else:
            rows.append([(False, part)] if part else [])
    return [*rows[0], (True, words[first:last]), *rows[1]]


def _upper_words(words: list[dict]) -> int:
    """How many of the first words stand above. The rest stands below."""
    count = len(words)
    if count < 3:
        return 0
    weights = [_weight(word, word is words[-1]) for word in words]

    def cost(cut: int) -> float:
        letters = len(" ".join(word["text"] for word in words[:cut]))
        left = _plain(words[cut - 1]["text"])
        result = 1.2 * abs(cut - count * 0.4) + max(0, letters - 12)
        result += 2.5 if left in OPEN_WORDS else 0
        result -= 1.5 if words[cut - 1]["stop"] else 0
        # The word that matters most belongs below, where the eye goes last.
        return result + (3 if max(weights[:cut]) > max(weights[cut:]) else 0)

    return min(range(1, count), key=cost)


@lru_cache(maxsize=512)
def _font(size: int):
    from PIL import ImageFont

    # The same simple spacing in every place, also where Pillow has no Raqm.
    return ImageFont.truetype(str(FONT_FILE), size, layout_engine=ImageFont.Layout.BASIC)


def _tracking(size: float) -> float:
    return round(TRACKING * size, 2)


@lru_cache(maxsize=4096)
def _shape(text: str, size: int) -> tuple:
    """Width of a word as FFmpeg draws it, and its highest and lowest ink in each column.

    Heights count from the line on which the letters stand. Up is negative.
    """
    import numpy
    from PIL import Image, ImageDraw

    font, gap = _font(size), _tracking(size)
    x, places = 0.0, []
    for letter in text:
        places.append(x)
        x += font.getlength(letter) + gap
    width = max(1, math.ceil(x - gap))
    above, below = round(size * 1.1), round(size * 0.4)
    image = Image.new("L", (width + 2, above + below), 0)
    draw = ImageDraw.Draw(image)
    for letter, place in zip(text, places, strict=True):
        draw.text((place, above), letter, font=font, fill=255, anchor="ls")
    ink = numpy.asarray(image) > 100
    some = ink.any(axis=0)
    top = numpy.where(some, ink.argmax(axis=0) - above, 10**6)
    bottom = numpy.where(some, below - ink[::-1].argmax(axis=0), -(10**6))
    return x - gap, top, bottom


def _row(words: list[dict], size: int) -> dict:
    """One row of words that starts at 0, 0."""
    import numpy

    space = _font(size).getlength(" ") + 2 * _tracking(size)
    x, placed, tops, bottoms = 0.0, [], [], []
    for word in words:
        width, top, bottom = _shape(word["text"], size)
        placed.append({**word, "x": x, "y": 0.0, "size": size, "width": width})
        tops.append((round(x), top))
        bottoms.append((round(x), bottom))
        x += width + space
    total = max(at + len(top) for at, top in tops)
    high, low = numpy.full(total, 10**6), numpy.full(total, -(10**6))
    for at, top in tops:
        high[at : at + len(top)] = numpy.minimum(high[at : at + len(top)], top)
    for at, bottom in bottoms:
        low[at : at + len(bottom)] = numpy.maximum(low[at : at + len(bottom)], bottom)
    return {"words": placed, "width": x - space, "high": high, "low": low, "size": size}


def _between(upper: dict, lower: dict, shift: int) -> float:
    """Distance of two rows, so close that their letters almost touch. shift moves the lower one."""
    import numpy

    # Letters next to each other also need some air, so every column counts for its neighbours.
    air = max(3, round(min(upper["size"], lower["size"]) * 0.09))
    low, high = upper["low"], lower["high"]
    left, right = min(0, shift), max(len(low), len(high) + shift)
    first = numpy.full(right - left + 2 * air, -(10**6))
    second = numpy.full(right - left + 2 * air, 10**6)
    for step in range(-air, air + 1):
        start = air - left + step
        first[start : start + len(low)] = numpy.maximum(first[start : start + len(low)], low)
    start = air - left + shift
    second[start : start + len(high)] = high
    close = int((first - second).max()) + air
    # Rows that hardly stand over each other must not look like one row.
    shared = min(len(low), len(high) + shift) - max(0, shift)
    apart = shared < 0.5 * min(len(low), len(high))
    return max(close, (0.95 if apart else 0.62) * lower["size"])


def _block(
    words: list[dict], small: int, big: int, widest: float, turn: int, form: str = "mixed"
) -> dict:
    """Rows of big and small words, close together. It starts at 0, 0.

    form: "mixed" (big and small rows), "line" (one row) or "stack" (one word in each row).
    """
    if form == "mixed" and all(_plain(word["text"]) in SMALL_WORDS for word in words):
        form = "line"
    if form == "line":
        parts = [(True, words)]
    elif form == "stack":
        parts = [(True, [word]) for word in words]
        big = min(big, *(int(big * widest / _row(row, big)["width"]) for _, row in parts))
    else:
        parts = _rows(words)
    rows = []
    for is_big, part in parts:
        size = big if is_big else small
        wide = _row(part, size)["width"]
        if wide > widest:
            size = max(12, int(size * widest / wide))
        rows.append([is_big, part, size])
    large = max(size for is_big, _, size in rows if is_big)
    drawn = [
        _row(part, size if is_big else min(size, max(12, round(large / 1.55))))
        for is_big, part, size in rows
    ]
    total = max(row["width"] for row in drawn)
    y, placed, before, before_x = 0.0, [], None, 0.0
    middle = next((number for number, row in enumerate(rows) if row[0]), 0)
    for number, row in enumerate(drawn):
        # Small rows go to the left or right end of the big one, not to the middle.
        x = (total - row["width"]) * ((turn + (number > middle)) % 2)
        if before is not None:
            y += _between(before, row, round(x - before_x))
        placed += [{**word, "x": word["x"] + x, "y": y} for word in row["words"]]
        before, before_x = row, x
    top = -drawn[0]["high"].min()
    bottom = y + drawn[-1]["low"].max()
    placed = [{**word, "y": word["y"] + top} for word in placed]
    return {"words": placed, "width": total, "height": float(top + bottom)}


def _moved(block: dict, x: float, y: float) -> list[dict]:
    return [{**word, "x": word["x"] + x, "y": word["y"] + y} for word in block["words"]]


def _during(phrase: dict, seen: list[dict]) -> list[dict]:
    """What the picture shows while a phrase is on it. Always at least one moment."""
    now = [one for one in seen if phrase["start"] <= one["at"] <= phrase["end"]]
    middle = (phrase["start"] + phrase["end"]) / 2
    return now or sorted(seen, key=lambda one: abs(one["at"] - middle))[:1]


def _new_pictures(seen: list[dict]) -> list[float]:
    """The last moment before each camera change."""
    import numpy

    found = []
    for one, after in zip(seen, seen[1:], strict=False):
        first, second = one["light"].astype(float).ravel(), after["light"].astype(float).ravel()
        spread = first.std() * second.std()
        alike = ((first - first.mean()) * (second - second.mean())).mean() / max(spread, 1)
        if alike < 0.4 and numpy.abs(first - second).mean() > 20:
            found.append(one["at"])
    return found


def _head(phrase: dict, seen: list[dict], width: int, height: int) -> dict | None:
    """The space in pixels that the faces use while this phrase is shown, or None without a face.

    hair and crown: how far the hair goes beside and above the face that was found.
    """
    now = _during(phrase, seen)
    with_face = [one for one in now if one["faces"]]
    if not with_face or len(with_face) * 4 < len(now):
        return None
    boxes = []
    for one in with_face:
        tall = one["faces"][0][3] - one["faces"][0][1]
        # Someone much smaller stands in the background.
        boxes += [face for face in one["faces"] if face[3] - face[1] >= 0.5 * tall]
    middle = sorted((one["faces"][0][0] + one["faces"][0][2]) / 2 for one in with_face)
    alone = max(len(one["faces"]) for one in with_face) == 1
    return {
        "left": min(box[0] for box in boxes) * width,
        "right": max(box[2] for box in boxes) * width,
        "top": min(box[1] for box in boxes) * height,
        "chin": max(box[3] + 0.06 * (box[3] - box[1]) for box in boxes) * height,
        "hair": 0.3 * max(box[2] - box[0] for box in boxes) * width,
        "crown": 0.38 * max(box[3] - box[1] for box in boxes) * height,
        "center": (middle[len(middle) // 2] if alone else 0.5) * width,
    }


def _format(width: int, height: int) -> str:
    return "tall" if height > 1.2 * width else "wide" if width > 1.2 * height else "even"


def _above(
    words, head, small, big, widest, box, turn, last_side, light
) -> tuple[str, list[dict]] | None:
    """Put the first words above the head, or beside it. None when there is no good place."""
    left, top, right, bottom = box
    air = 0.015 * (bottom - top)
    middle = (head["top"] + head["chin"]) / 2
    best = None
    if all(_weight(word, False) < 0 for word in words):
        # "and if" must not be as loud as the word that matters.
        big = round((small + big) / 2)
    # First beside the hair. When the head fills the picture, over the hair but not the face.
    for hair, least in ((1.0, 0.6), (0.35, 0.7)):
        x_left = head["left"] - hair * head["hair"]
        x_right = head["right"] + hair * head["hair"]
        spaces = {
            "above": (left, top, right, head["top"] - (0.3 + 0.7 * hair) * head["crown"] - air),
            "left": (left, top, x_left - air, head["chin"]),
            "right": (x_right + air, top, right, head["chin"]),
        }
        for side, (x0, y0, x1, y1) in spaces.items():
            if x1 - x0 < small or y1 - y0 < 0.5 * small:
                continue
            for form in ("mixed", "line" if side == "above" else "stack"):
                block = _block(words, small, big, min(widest, x1 - x0), turn, form)
                scale = min(1.0, (x1 - x0) / block["width"], (y1 - y0) / block["height"])
                if scale < 1:
                    sizes = int(small * scale), int(big * scale)
                    block = _block(words, *sizes, min(widest, x1 - x0), turn, form)
                sizes = [word["size"] for word in block["words"]]
                if min(sizes) < least * small or block["height"] > y1 - y0 + 2:
                    continue
                # Words that jump from side to side are hard to read, so the last side counts more.
                score = sum(sizes) / len(sizes) + 0.5 * max(sizes)
                score *= 1.25 if side == last_side else 1.1 if side == "above" else 1
                score *= 0.8 if form == "stack" and len(words) > 1 else 1
                free = max(0.0, x1 - x0 - block["width"])
                if side == "above":
                    # Not in the middle: a little to the side with more room.
                    to_left = head["center"] - left > right - head["center"]
                    x = x0 + free * (0.22 if to_left else 0.78)
                    y = max(y0, y1 - block["height"] - 0.12 * (y1 - y0))
                else:
                    x = x1 - block["width"] - free * 0.25 if side == "left" else x0 + free * 0.25
                    y = min(max(y0, middle - block["height"] * 0.75), y1 - block["height"])
                placed = _moved(block, x, y)
                # A dark, quiet place is best. A logo or a lamp is light.
                score *= 1 - 0.4 * max(light(word) for word in placed)
                if best is None or score > best[0]:
                    best = (score, side, placed)
        if best:
            return best[1:]
    return None


def place(found: list[dict], seen: list[dict], width: int, height: int) -> list[dict]:
    """Give every word of every phrase a size and a place in pixels. Faces stay free."""
    kind, short = _format(width, height), min(width, height)
    small, big = (round(part * short) for part in SIZES[kind][:2])
    widest = SIZES[kind][2] * short
    side_edge, top_edge, bottom_edge = EDGES[kind]
    box = (side_edge * width, top_edge * height, (1 - side_edge) * width, bottom_edge * height)
    last_side, result, changes = "", [], _new_pictures(seen)
    for number, phrase in enumerate(found):
        # Words that were already said do not stay for the next camera.
        said = max(word["end"] for word in phrase["words"])
        change = next((at for at in changes if said <= at + 0.2 and at < phrase["end"]), None)
        if change is not None:
            phrase = {**phrase, "end": max(said, change)}
        words, head, turn = phrase["words"], _head(phrase, seen, width, height), number % 2
        placed, now = [], _during(phrase, seen)

        def light(word: dict, now=now) -> float:
            return _light(word, now, width, height)

        if head:
            cut = _upper_words(words)
            upper = None
            if cut:
                upper = _above(words[:cut], head, small, big, widest, box, turn, last_side, light)
            if upper:
                last_side, placed = upper
                words = words[cut:]
        low = min(head["chin"] + 0.02 * height, box[3]) if head else 0.56 * height
        block = _block(words, small, big, widest, turn)
        room = box[3] - low
        if block["height"] > room:
            # A face that fills the picture. The words may touch the chin, but stay readable.
            scale = max(0.62, room / block["height"])
            block = _block(words, round(small * scale), round(big * scale), widest, turn)
        free = max(0.0, room - block["height"])
        y = box[3] - block["height"] - free * (0.55 if head else 0.25)
        center = head["center"] if head else width / 2
        x = min(max(center - block["width"] / 2, box[0]), box[2] - block["width"])
        placed += _moved(block, x, y)
        for word in placed:
            result.append({**word, "until": phrase["end"], "light": light(word)})
    return result


def _light(word: dict, now: list[dict], width: int, height: int) -> float:
    """How light the picture is behind a word: 0 is black, 1 is white."""
    lights = []
    for one in now:
        rows, columns = one["light"].shape
        top = int((word["y"] - 0.75 * word["size"]) / height * rows)
        bottom = int(word["y"] / height * rows) + 1
        left = int(word["x"] / width * columns)
        right = int((word["x"] + word["width"]) / width * columns) + 1
        part = one["light"][max(0, top) : max(1, bottom), max(0, left) : max(1, right)]
        if part.size:
            lights.append(float(part.max()) / 255)
    return max(lights, default=0.5)


def _stamp(value: float) -> str:
    hundredths = max(0, round(value * 100))
    return (
        f"{hundredths // 360000}:{hundredths // 6000 % 60:02}:"
        f"{hundredths // 100 % 60:02}.{hundredths % 100:02}"
    )


@lru_cache(maxsize=1)
def _heights() -> tuple[float, float]:
    """FFmpeg's size of a font is ascent and descent together. (that size, ascent) per letter size."""
    ascent, descent = _font(1000).getmetrics()
    return (ascent + descent) / 1000, ascent / 1000


def write(placed: list[dict], start: float, end: float, width: int, height: int, path: str) -> bool:
    """Write the words that are seen from start to end as an ASS file. False when there are none."""
    line, ascent = _heights()
    events = []
    for word in placed:
        begin, finish = max(0.0, word["start"] - start), min(end, word["until"]) - start
        if finish - begin < 0.02 or word["start"] >= end:
            continue
        size, text = word["size"], word["text"]
        text = text.replace("\\", "/").replace("{", "(").replace("}", ")")
        gap = _tracking(size)
        # The point in the middle of the word, so it can grow from there.
        x = word["x"] + (word["width"] + gap) / 2
        y = word["y"] + (line / 2 - ascent) * size
        look = f"\\an5\\pos({x:.1f},{y:.1f})\\fs{size * line:.1f}\\fsp{gap}"
        if word["start"] >= start - 0.01:
            # Every word comes in when it is said. A word that is already there does not come again.
            look += "\\fscx86\\fscy86\\t(0,130,0.6,\\fscx100\\fscy100)"
            come = 70
        else:
            come = 0
        go = 50 if word["until"] <= end + 0.01 else 0
        look += f"\\fad({come},{go})"
        times = f"{_stamp(begin)},{_stamp(finish)},Words,,0,0,0,,"
        # A soft shadow. On a light picture white words need much more of it.
        dark = min(1.0, max(0.0, (word["light"] - 0.25) / 0.45))
        soft, thick = size * (0.05 + 0.03 * dark), size * (0.012 + 0.03 * dark)
        clear = round(255 * (0.62 - 0.4 * dark))
        shadow = (
            f"\\1a&H{clear:02X}&\\3a&H{clear:02X}&\\1c&H000000&\\bord{thick:.1f}\\blur{soft:.1f}"
        )
        events.append(f"Dialogue: 0,{times}{{{look}{shadow}}}{text}")
        events.append(f"Dialogue: 1,{times}{{{look}}}{text}")
    if not events:
        return False
    with open(path, "w", encoding="utf-8") as file:
        file.write(
            f"[Script Info]\nScriptType: v4.00+\nPlayResX: {width}\nPlayResY: {height}\n"
            "WrapStyle: 2\nScaledBorderAndShadow: yes\n\n[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, BackColour, Bold,"
            " BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
            f"Style: Words,{FONT_NAME},100,&H00FFFFFF,&H00000000,&H00000000,0,1,0,0,5,0,0,0,1\n"
            "\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV,"
            " Effect, Text\n" + "\n".join(events) + "\n"
        )
    return True


def font_folder(folder: str) -> str:
    """Copy the font next to the caption files. FFmpeg cannot open every Windows path."""
    target = Path(folder) / "fonts" / FONT_FILE.name
    if not target.is_file() or target.stat().st_size != FONT_FILE.stat().st_size:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(FONT_FILE, target)
    return f"{folder}/fonts"
