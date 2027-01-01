"""The caption styles "signature" and "magazine": a few words like the title of a poster.

The word that matters most is large, with color, in a letter with serifs. The words before and after
it stand close to it, in other letters. "signature" ends a sentence with a line drawn by hand.

Phrases, the map of free places and the camera changes come from core/captions.py. Every word comes
when it is said, at the place that is kept free for it.
"""

import math
from functools import lru_cache
from pathlib import Path

from core import captions

FOLDER = Path(__file__).with_name("fonts")
# For each letter: the file, the name that FFmpeg knows, and the space between letters.
FONTS = {
    "sans": ("InterDisplay-ExtraBold.otf", "Inter Display ExtraBold", -0.045),
    "quiet": ("InterDisplay-SemiBold.otf", "Inter Display SemiBold", -0.045),
    "slanted": ("RelentSlanted.otf", "Relent Slanted", -0.04),
    "display": ("RelentDisplaySerif.ttf", "Relent Display Serif", -0.03),
    "serif": ("RelentGaramond-Medium.ttf", "Relent Garamond Medium", -0.02),
    "serif_bold": ("RelentGaramond-Bold.ttf", "Relent Garamond Bold", -0.02),
}
# The letters that the three small files have. Other words use the big ones.
SMALL_FILES = {"display": "slanted", "serif": "slanted", "serif_bold": "slanted"}

# Colors of the large word, from top to bottom: in a usual place, and on a white wall.
COLORS = {
    "red": (("#FF2222", "#F50A0A"), ("#E00000", "#C40000")),
    "yellow": (("#FFEC00", "#FFC400"), ("#D08A00", "#A86600")),
    "green": (("#5CFF93", "#1FD564"), ("#0C9A45", "#077A35")),
    "white": (("#FFFFFF", "#F1F1F1"), ("#171A1E", "#171A1E")),
}
INK = "#171A1E"
WHITE, CREAM = ("#FFFFFF", "#FFFFFF"), ("#FFFFFF", "#FFF2C2")

# first, second: letters of the rows before the large word. last: of the rows after it. All sizes
# are parts of the size of the large word. air: between two rows. capitals: for the other words.
LOOKS = {
    "signature": {
        "color": "red",
        "key": "display",
        "first": ("slanted", 0.64),
        "second": ("quiet", 0.52),
        "last": ("sans", 0.66),
        "other": WHITE,
        "capitals": False,
        "air": 0.015,
        "line": True,
        "sizes": {"tall": 0.215, "even": 0.19, "wide": 0.17},
    },
    "magazine": {
        "color": "yellow",
        "key": "serif",
        "first": ("slanted", 0.32),
        "second": ("slanted", 0.32),
        "last": ("serif_bold", 0.37),
        "other": CREAM,
        "capitals": True,
        "air": 0.025,
        "line": False,
        "sizes": {"tall": 0.31, "even": 0.27, "wide": 0.24},
    },
}
# The widest row, the smallest letters, as parts of the short side. The letters of a usual and of
# the longest phrase, and the height at which the words stand when nothing is in the way.
FORMS = {
    "tall": (0.84, 0.056, 19, 31, 0.66),
    "even": (0.8, 0.05, 19, 31, 0.74),
    "wide": (0.86, 0.046, 20, 33, 0.74),
}
MAX_WORDS = 7
# The line: how high it is as a part of its width, how thick as a part of the large word, and the
# seconds until it is drawn. It is not drawn when it cannot be seen for this long after that.
LINE_HEIGHT, LINE_THICK, LINE_SECONDS, LINE_SEEN = 0.2, 0.04, 0.42, 0.15
# "template you | can create": these words belong to the verb after them.
SUBJECTS = frozenset("you we they he she it i who that this there".split())
VERBS = frozenset(
    "can can't could will won't would should may might must do don't does doesn't did didn't have "
    "has had am are is was were want wanted need needed know knew think thought get got go went "
    "say said see saw make made take took feel felt like love just never always".split()
)
# The steps of the color from top to bottom in the finished video.
BANDS = 14


def color_of(timeline: dict) -> str:
    """The color of the large word: what the user chose, or the usual one of this style."""
    return timeline.get("caption_color") or LOOKS[timeline["caption_style"]]["color"]


def phrases(words: list[dict], kind: str) -> list[dict]:
    """Short phrases with one word that matters. That word is seen long enough to be read."""
    usual, longest = FORMS[kind][2:4]

    def cost_of(words: list[dict], first: int, last: int) -> float:
        part = words[first:last]
        letters = len(" ".join(word["text"] for word in part))
        if len(part) > 1 and letters > longest:
            return math.inf
        until = captions._stays(words, last)
        seconds = until - part[0]["start"]
        cost = 0.014 * (letters - usual) ** 2 + (2.5 if len(part) == 1 else 0)
        cost += 7 * max(0, 1 - seconds) + 2 * max(0, seconds - 3)
        key = part[captions._loudest(part)]
        cost += 9 * max(0, captions.SHORTEST_BIG - (until - key["start"]))
        cost += 3 if max(captions._weights(part, until)) <= 0 else 0
        for word, after in zip(part, part[1:], strict=False):
            cost += 4 * word["stop"] + (4 if after["start"] - word["end"] > 0.6 else 0)
        if last < len(words) and not part[-1]["stop"]:
            left, right = (captions._plain(one["text"]) for one in (part[-1], words[last]))
            cost += 5 if left in SUBJECTS and right in VERBS else 0
        return cost + captions.break_cost(words, first, last)

    found = captions.split(words, cost_of, MAX_WORDS)
    for phrase, after in zip(found, [*found[1:], None], strict=False):
        captions._give_time(phrase, after)
        weights = captions._weights(phrase["words"], phrase["end"])
        for word, weight in zip(phrase["words"], weights, strict=True):
            word["weight"] = weight
    return found


@lru_cache(maxsize=256)
def _font(name: str, size: int):
    from PIL import ImageFont

    file = str(FOLDER / FONTS[name][0])
    return ImageFont.truetype(file, size, layout_engine=ImageFont.Layout.BASIC)


@lru_cache(maxsize=16)
def _heights(name: str) -> tuple[float, float]:
    """FFmpeg's size of a font is ascent and descent together. (that size, ascent) per letter size."""
    ascent, descent = _font(name, 1000).getmetrics()
    return (ascent + descent) / 1000, ascent / 1000


@lru_cache(maxsize=2048)
def _knows(name: str, text: str) -> bool:
    """True when a small font file has all these letters."""
    font = _font(name, 40)
    missing = bytes(font.getmask("\uffff"))
    return all(letter == " " or bytes(font.getmask(letter)) != missing for letter in text)


def _letters_for(name: str, text: str) -> str:
    return name if name not in SMALL_FILES or _knows(name, text) else SMALL_FILES[name]


@lru_cache(maxsize=4096)
def _shape(text: str, name: str, size: int) -> tuple:
    """Width of a word, and its highest and lowest ink in each column, with room at both sides.

    Slanted letters go further than their own width, so the columns start 0.4 letters earlier.
    """
    import numpy
    from PIL import Image, ImageDraw

    font, gap, side = _font(name, size), _gap(name, size), round(0.4 * size)
    x, places = 0.0, []
    for letter in text:
        places.append(x)
        x += font.getlength(letter) + gap
    width = max(1.0, x - gap)
    above, below = round(size * 1.15), round(size * 0.5)
    image = Image.new("L", (math.ceil(width) + 2 * side, above + below), 0)
    draw = ImageDraw.Draw(image)
    for letter, place in zip(text, places, strict=True):
        draw.text((side + place, above), letter, font=font, fill=255, anchor="ls")
    ink = numpy.asarray(image) > 100
    some = ink.any(axis=0)
    high = numpy.where(some, ink.argmax(axis=0) - above, 10**6)
    low = numpy.where(some, below - ink[::-1].argmax(axis=0), -(10**6))
    return width, high, low


def _gap(name: str, size: float) -> float:
    return round(FONTS[name][2] * size, 2)


def _row(words: list[dict], name: str, size: int, pad: int) -> dict:
    """One row of words. Its ink starts pad columns before 0."""
    import numpy

    used = [_letters_for(name, word["text"]) for word in words]
    space = 0.25 * size
    x, placed, inks = 0.0, [], []
    for word, letters in zip(words, used, strict=True):
        width, high, low = _shape(word["text"], letters, size)
        placed.append({**word, "x": x, "y": 0.0, "size": size, "width": width, "font": letters})
        inks.append((round(x) - round(0.4 * size) + pad, high, low))
        x += width + space
    total = math.ceil(x - space) + 2 * pad
    high, low = numpy.full(total, 10**6), numpy.full(total, -(10**6))
    for at, top, bottom in inks:
        first, last = max(0, at), min(total, at + len(top))
        high[first:last] = numpy.minimum(high[first:last], top[first - at : last - at])
        low[first:last] = numpy.maximum(low[first:last], bottom[first - at : last - at])
    return {"words": placed, "width": x - space, "high": high, "low": low, "size": size}


def _parts(words: list[dict], look: dict) -> tuple[list, list, list]:
    """(rows before, the large row, rows after). A row is (words, letters, part of the size)."""
    weights = [captions._known_weight(word) for word in words]
    key = max(range(len(words)), key=lambda number: (weights[number], number))

    def halves(part: list[dict]) -> list[list[dict]]:
        letters = [len(word["text"]) + 1 for word in part]
        if len(part) < 3 or sum(letters) <= 15:
            return [part] if part else []

        def cost(cut: int) -> float:
            # A row does not end with "the", just like a phrase.
            uneven = abs(sum(letters[:cut]) - sum(letters[cut:]))
            return uneven + 1.5 * max(0.0, captions.break_cost(part, 0, cut))

        cut = min(range(1, len(part)), key=cost)
        return [part[:cut], part[cut:]]

    first = key
    if key and sum(len(word["text"]) for word in words[:key]) == 1:
        # "I did": one letter alone in a row looks like a mistake.
        first = 0
    before, after = halves(words[:first]), halves(words[key + 1 :])
    if len(before) == 1:
        # Small words alone are quiet: "a", "of the". Else the first row is strong.
        strong = max(captions._known_weight(word) for word in before[0]) > 0
        upper = [(before[0], *look["first" if strong else "second"])]
    else:
        upper = [
            (part, *look[name]) for part, name in zip(before, ("first", "second"), strict=False)
        ]
    return upper, words[first : key + 1], [(part, *look["last"]) for part in after]


def _block(words: list[dict], look: dict, size: int, widest: float, least: int) -> dict:
    """All rows, so close that their letters almost touch. It starts at 0, 0."""
    upper, key, lower = _parts(words, look)
    if captions._known_weight(key[-1]) <= 0:
        # No word here matters more than another, so the large one is not that large.
        size = round(0.72 * size)
    pad = round(widest)
    while True:
        middle = _row(key, look["key"], size, pad)
        if middle["width"] <= widest or size <= least:
            break
        size = max(least, min(size - 1, int(size * widest / middle["width"])))

    def other(part: list[dict], name: str, share: float) -> dict:
        now = max(least, round(share * size))
        said = [{**word, "text": _said(word, look)} for word in part]
        row = _row(said, name, now, pad)
        if row["width"] > widest:
            row = _row(said, name, max(12, int(now * widest / row["width"])), pad)
        return row

    above = [other(*part) for part in reversed(upper)]
    below = [other(*part) for part in lower]
    for word in middle["words"]:
        word["key"] = True
    placed = list(middle["words"])
    left, right = 0.0, middle["width"]
    high, low = middle["high"].copy(), middle["low"].copy()
    air = max(1, round(look["air"] * size))
    under = (0.0, middle["width"], 0.0, size)
    for rows, upward in ((above, True), (below, False)):
        edge, last = (high, middle) if upward else (low, middle)
        level = 0.0
        for row in rows:
            # Two rows of small letters need a little more air than a row at the large word.
            far = air if last is middle else max(air, round(0.07 * row["size"]))
            x, far = _nearest(edge, row, upward, far, (left, right), level, last)
            level = -far if upward else far
            placed += [{**word, "x": word["x"] + x, "y": level} for word in row["words"]]
            left, right = min(left, x), max(right, x + row["width"])
            _add(edge, row["high" if upward else "low"], round(x), level, upward)
            last = row
            if not upward:
                under = (x, x + row["width"], level, row["size"])
    top, bottom = float(high.min()), float(low.max())
    line = None
    if look["line"]:
        # As wide as the last row, but not too short and not wider than all rows.
        wide = min(max(under[1] - under[0], 1.7 * size), 1.1 * (right - left), widest)
        from_x = min(max(left, under[0] - 0.02 * size), max(left, right - wide))
        line = (from_x, bottom + 0.1 * size, wide, LINE_THICK * size)
    placed = [{**word, "x": word["x"] - left, "y": word["y"] - top} for word in placed]
    block = {"words": placed, "width": right - left, "height": bottom - top, "line": None}
    if line:
        block["line"] = (line[0] - left, line[1] - top, *line[2:])
    return block


def _said(word: dict, look: dict) -> str:
    if look["capitals"]:
        return word["text"].upper()
    ends = word["stop"] == 2 and word["text"][-1:].isalnum()
    return word["text"] + ("." if ends else "")


def _nearest(edge, row, upward, air, span, level, last) -> tuple[float, float]:
    """(x, distance) of the place where this row comes closest to the rows that are there already."""
    import numpy

    ink = row["low"] if upward else row["high"]
    left, right = span
    room = (right - left) - row["width"]
    ways = [left + room * step / 16 for step in range(17)]
    # Letters beside each other also need some air.
    wide = max(1, round(0.05 * row["size"]))
    # A row never goes up or down so far that it looks like one row with the one before it.
    least = abs(level) + (0.5 * last["size"] if upward else 0.52 * row["size"])
    best = None
    for x in ways:
        at = round(x)
        first, stop = max(0, at), min(len(edge), at + len(ink))
        part, there = ink[first - at : stop - at], edge[first:stop]
        far = least
        for step in (-wide, 0, wide):
            other = numpy.roll(there, step)
            gap = (part - other).max() if upward else (other - part).max()
            far = max(far, float(gap) + air)
        side = abs(x + row["width"] / 2 - (left + right) / 2)
        cost = far + 0.16 * side
        if best is None or cost < best[0] - 1e-6:
            best = cost, x, far
    return best[1], best[2]


def _add(edge, ink, at: int, level: float, upward: bool) -> None:
    """The row belongs to the block now, so the next one keeps off it too."""
    import numpy

    first, stop = max(0, at), min(len(edge), at + len(ink))
    part = ink[first - at : stop - at] + round(level)
    some = abs(ink[first - at : stop - at]) < 10**5
    better = (
        numpy.minimum(edge[first:stop], part) if upward else numpy.maximum(edge[first:stop], part)
    )
    edge[first:stop] = numpy.where(some, better, edge[first:stop])


def _line_of(phrase: dict, shot: dict, last: float) -> tuple[float, float] | None:
    """When the line starts and when it is drawn. None when this phrase has no line.

    last: the end of the edit. A phrase may stay longer than that, but nobody sees it.
    """
    words = phrase["words"]
    if words[-1]["stop"] < 2 or shot["end"] < phrase["end"] - 0.01:
        return None
    start = max(shot["start"], max(word["start"] for word in words) + 0.12)
    if start + LINE_SECONDS + LINE_SEEN > min(shot["end"], last):
        return None
    return start, start + LINE_SECONDS


def place(
    found: list[dict], seen: list[dict], width: int, height: int, style: str, color: str
) -> list[dict]:
    """A size, letters, color and a place for every word. The face stays free."""
    look, kind, short = LOOKS[style], captions.kind_of(width, height), min(width, height)
    size, (wide, least, _, _, usual) = look["sizes"][kind], FORMS[kind]
    side, top, bottom = captions.EDGES[kind]
    box = (side * width, top * height, (1 - side) * width, bottom * height)
    widest = min(wide * short, box[2] - box[0])
    changes = [one["new"] for one in seen if one.get("new") is not None]
    last, was_dark, result = None, False, []
    # The pictures were looked at about three times a second, up to the end of the edit.
    ends = max((one["at"] for one in seen), default=0.0) + 0.34
    for phrase in found:
        for shot in captions._shots(phrase, changes):
            now = captions._during(shot, seen)
            head = captions._head(shot, seen, width, height)
            free = captions._Free(now, head is not None, width, height)
            if any(abs(shot["start"] - at) < 0.05 for at in changes):
                # Another camera: the words may stand somewhere else.
                last = None
            drawn = _line_of(phrase, shot, ends)
            best = None
            for scale in (1.0, 0.85, 0.72, 0.6):
                block = _block(
                    shot["words"], look, round(scale * size * short), widest, round(least * short)
                )
                tall = block["height"]
                if drawn and block["line"]:
                    tall = block["line"][1] + LINE_HEIGHT * block["line"][2]
                spot = _spot(block["width"], tall, free, head, box, usual * height, last)
                cost = spot[0] + 2 * (1 - scale)
                if best is None or cost < best[0]:
                    best = cost, block, spot[1], spot[2], tall
                if spot[0] < 0.45:
                    break
            _, block, x, y, tall = best
            last = x + block["width"] / 2, y + tall / 2
            area = x, y, x + block["width"], y + block["height"]
            # Not one phrase dark and the next one white on the same shirt.
            dark = free.share(free.pales, area) >= (0.82 if was_dark and last else 0.9)
            was_dark = dark
            for word in block["words"]:
                if word["start"] >= shot["end"]:
                    continue
                here = {**word, "x": word["x"] + x, "y": word["y"] + y, "dark": dark}
                here |= {"start": max(word["start"], shot["start"]), "until": shot["end"]}
                here["still"] = shot["start"] > phrase["start"] and word["start"] < shot["start"]
                here["light"] = captions._light(here, now, width, height)
                large = word.get("key", False)
                here["ink"] = list(
                    COLORS[color][dark] if large else (INK, INK) if dark else look["other"]
                )
                here["glow"] = bool(large and style == "magazine" and not dark)
                here["key"], here["path"] = large, None
                result.append(here)
            if drawn and block["line"]:
                result.append(_drawn(block["line"], x, y, drawn, shot["end"], dark))
    return result


def _spot(wide, tall, free, head, box, usual, last) -> tuple[float, float, float]:
    """(cost, x, y) of the best place for a block: under the face, and quiet from phrase to phrase."""
    left, top, right, bottom = box
    center = head["center"] if head else (left + right) / 2
    start, tight = top, 0.0
    if head:
        # Not higher than the chin. A face that fills the picture leaves no other place.
        chin = (head["below"] or head["chin"]) + 0.01 * free.height
        start = min(max(top, chin), bottom - tall)
        # Too high for the room under the face: smaller words are better than words on the chin.
        tight = 14 * max(0.0, chin - start) / free.height
    span = max(0.0, right - left - wide)
    middles = [start + tall / 2 + max(0.0, bottom - tall - start) * step / 20 for step in range(21)]
    sides = [left + wide / 2 + span * step / 12 for step in range(13)]
    sides.append(min(max(center, left + wide / 2), right - wide / 2))
    if last:
        sides.append(min(max(last[0], left + wide / 2), right - wide / 2))
        middles.append(min(max(last[1], start + tall / 2), max(bottom, start + tall) - tall / 2))
    usual = max(usual, start + tall / 2) if start + tall / 2 < bottom - tall / 2 else usual
    best = None
    for middle in middles:
        for across in sides:
            x, y = across - wide / 2, middle - tall / 2
            area = x, y, x + wide, y + tall
            # Here the words are close together, so text behind them disturbs more.
            cost = tight + free.bad(area) + 5 * free.share(free.texts, area)
            cost += 4 * abs(across - center) / free.width + 0.9 * abs(middle - usual) / free.height
            if last:
                # Words that jump are hard to read.
                cost += 0.5 * abs(across - last[0]) / free.width
                cost += 0.7 * abs(middle - last[1]) / free.height
            if best is None or cost < best[0] - 1e-9:
                best = cost, x, y
    return best


@lru_cache(maxsize=1)
def _stroke() -> tuple:
    """The line in a square of 1 by 1, as three parts: to the right, back, and to the right again."""
    # Four points of a curve for each part. The curve turns without a corner.
    curves = (
        ((0.0, 0.06), (0.4, -0.02), (1.0, -0.08), (1.0, 0.14)),
        ((1.0, 0.34), (0.17, 0.38), (0.17, 0.62)),
        ((0.17, 0.8), (0.55, 0.72), (0.74, 1.0)),
    )
    parts, last = [], None
    for curve in curves:
        points = curve if last is None else (last, *curve)
        part = []
        for step in range(21):
            t = step / 20
            share = ((1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t**3)
            part.append(
                tuple(
                    sum(s * p[axis] for s, p in zip(share, points, strict=True)) for axis in (0, 1)
                )
            )
        parts.append(part)
        last = points[-1]
    return tuple(tuple(part) for part in parts)


def _drawn(line: tuple, x: float, y: float, when: tuple, until: float, dark: bool) -> dict:
    """The line under the words, as an entry like a word. path: three shapes, drawn one by one."""
    left, top, wide, thick = line[0] + x, line[1] + y, line[2], line[3]
    high = LINE_HEIGHT * wide
    every = [[(left + a * wide, top + b * high) for a, b in part] for part in _stroke()]
    count, number, path = sum(len(part) - 1 for part in every), 0, []
    for part in every:
        one, two = [], []
        for step, (px, py) in enumerate(part):
            ax, ay = part[max(0, step - 1)]
            bx, by = part[min(len(part) - 1, step + 1)]
            far = math.hypot(bx - ax, by - ay) or 1.0
            # Thin at both ends, like a pen that lands and leaves.
            half = thick / 2 * max(0.1, math.sin(math.pi * (number + step) / count) ** 0.6)
            one.append(
                (round(px - (by - ay) / far * half, 1), round(py + (bx - ax) / far * half, 1))
            )
            two.append(
                (round(px + (by - ay) / far * half, 1), round(py - (bx - ax) / far * half, 1))
            )
        number += len(part) - 1
        path.append([list(point) for point in [*one, *reversed(two)]])
    # Its box is the same as that of a word of this size, for the zooms. See caption_boxes.
    size = high / 0.95
    color = INK if dark else "#FFFFFF"
    entry = {"text": "", "font": "line", "start": when[0], "until": until, "x": left, "width": wide}
    entry |= {"y": top + 0.75 * size, "size": size, "light": 0.0, "dark": dark, "still": False}
    return {**entry, "ink": [color, color], "glow": False, "key": False, "path": path}


def _bgr(color: str) -> str:
    return f"&H{color[5:7]}{color[3:5]}{color[1:3]}&"


def _mix(ink: list[str], share: float) -> str:
    """The color at this part of the way from the first to the second one."""
    first, last = ([int(one[n : n + 2], 16) for n in (1, 3, 5)] for one in ink)
    return "#" + "".join(
        f"{round(a + (b - a) * share):02X}" for a, b in zip(first, last, strict=True)
    )


def write(placed: list[dict], start: float, end: float, width: int, height: int, path: str) -> bool:
    """Write the words that are seen from start to end as an ASS file. False when there are none."""
    events = []
    for word in placed:
        begin, finish = max(0.0, word["start"] - start), min(end, word["until"]) - start
        if finish - begin < 0.02 or word["start"] >= end:
            continue
        times = f"{captions._stamp(begin)},{captions._stamp(finish)},Words,,0,0,0,,"
        new = word["start"] >= start - 0.01 and not word["still"]
        go = 60 if word["until"] <= end + 0.01 else 0
        if word["path"]:
            events += _line_events(word, times, new, go, width, height)
        else:
            events += _word_events(word, times, new, go, width)
    if not events:
        return False
    with open(path, "w", encoding="utf-8") as file:
        head = captions.ass_head(width, height, FONTS["sans"][1])
        file.write(head + "\n".join(events) + "\n")
    return True


def _word_events(word: dict, times: str, new: bool, go: int, width: int) -> list[str]:
    name, size = word["font"], word["size"]
    line, ascent = _heights(name)
    text = word["text"].replace("\\", "/").replace("{", "(").replace("}", ")")
    gap = _gap(name, size)
    x = word["x"] + (word["width"] + gap) / 2
    y = word["y"] + (line / 2 - ascent) * size
    look = f"\\an5\\fn{FONTS[name][1]}\\fs{size * line:.1f}\\fsp{gap}"
    if word["key"]:
        # The large word grows a little. The others come up from below.
        look += f"\\pos({x:.1f},{y:.1f})"
        look += "\\fscx84\\fscy84\\t(0,170,0.5,\\fscx100\\fscy100)" if new else ""
    elif new:
        look += f"\\move({x:.1f},{y + 0.22 * size:.1f},{x:.1f},{y:.1f},0,140)"
    else:
        look += f"\\pos({x:.1f},{y:.1f})"
    look += f"\\fad({90 if new else 0},{go})"
    events = []
    if not word["dark"]:
        # A soft shadow. On a light picture the words need much more of it.
        much = min(1.0, max(0.0, (word["light"] - 0.2) / 0.45))
        thick, soft = size * (0.014 + 0.03 * much), size * (0.05 + 0.03 * much)
        clear = f"&H{round(255 * (0.55 - 0.37 * much)):02X}&"
        black = f"\\1a{clear}\\3a{clear}\\1c&H000000&\\3c&H000000&"
        events.append(
            f"Dialogue: 0,{times}{{{look}{black}\\bord{thick:.1f}\\blur{soft:.1f}}}{text}"
        )
    if word["glow"]:
        shine = f"\\1a&HFF&\\3a&HB4&\\3c{_bgr(word['ink'][1])}"
        shine += f"\\bord{0.05 * size:.1f}\\blur{0.13 * size:.1f}"
        events.append(f"Dialogue: 0,{times}{{{look}{shine}}}{text}")
    # The other words stand over the large one, where their letters touch.
    layer = 1 if word["key"] else 2
    if word["ink"][0] == word["ink"][1]:
        events.append(f"Dialogue: {layer},{times}{{{look}\\1c{_bgr(word['ink'][0])}}}{text}")
        return events
    top, bottom = gradient(word)
    steps = [round(top + (bottom - top) * step / BANDS) for step in range(BANDS + 1)]
    for step in range(BANDS):
        # The first and the last band also have what goes further, for example a very high letter.
        high = round(top - size) if not step else steps[step]
        low = round(bottom + size) if step == BANDS - 1 else steps[step + 1]
        ink = _bgr(_mix(word["ink"], (step + 0.5) / BANDS))
        band = f"\\clip(0,{max(0, high)},{width},{low})\\1c{ink}"
        events.append(f"Dialogue: {layer},{times}{{{look}{band}}}{text}")
    return events


def gradient(word: dict) -> tuple[float, float]:
    """The heights between which the color changes. The player uses the same numbers."""
    return word["y"] - 0.72 * word["size"], word["y"] + 0.12 * word["size"]


def _line_events(word: dict, times: str, new: bool, go: int, width: int, height: int) -> list[str]:
    """Each part of the line is uncovered from the side where the pen starts."""
    events, each = [], round(LINE_SECONDS * 1000 / 3)
    left, right = round(word["x"] - 0.05 * word["width"]), round(word["x"] + 1.05 * word["width"])
    for number, shape in enumerate(word["path"]):
        points = " ".join(f"{x:.1f} {y:.1f}" for x, y in shape[1:])
        drawing = f"m {shape[0][0]:.1f} {shape[0][1]:.1f} l {points}"
        show = ""
        if new:
            hidden = (right, right) if number == 1 else (left, left)
            show = f"\\clip({hidden[0]},0,{hidden[1]},{height})"
            show += f"\\t({each * number},{each * (number + 1)},\\clip({left},0,{right},{height}))"
        look = f"\\an7\\pos(0,0)\\fad(0,{go})\\p1{show}"
        if not word["dark"]:
            black = "\\1a&H78&\\3a&H78&\\1c&H000000&\\3c&H000000&"
            events.append(
                f"Dialogue: 0,{times}{{{look}{black}\\bord2\\blur{0.06 * word['size']:.1f}}}{drawing}"
            )
        events.append(f"Dialogue: 2,{times}{{{look}\\1c{_bgr(word['ink'][0])}}}{drawing}")
    return events
