"""The caption styles "signature" and "magazine": a few words like the title of a poster.

The word that matters most is large, with color, in a letter with serifs. The words before and after
it stand close to it, in other letters. "signature" ends a sentence with a line drawn by hand.

Phrases, the map of free places and the camera changes come from core/captions.py. Every word comes
when it is said, at the place that is kept free for it.
"""

import math
import re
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
    "marker": ("RelentMarker.ttf", "Relent Marker", -0.01),
    # The letters of a script hold each other, so there is no other space between them.
    "script": ("RelentScript.ttf", "Relent Script", 0.0),
}
# The letters that the small files have. Other words use the big ones.
SMALL_FILES = dict.fromkeys(("display", "serif", "serif_bold", "marker", "script"), "slanted")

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
    "marker": {
        "color": "yellow",
        "key": "marker",
        "first": ("marker", 0.6),
        "second": ("marker", 0.6),
        "last": ("marker", 0.6),
        "other": WHITE,
        "capitals": False,
        "air": 0.02,
        "line": True,
        "sizes": {"tall": 0.245, "even": 0.215, "wide": 0.19},
    },
    "script": {
        "color": "white",
        "key": "script",
        "first": ("script", 0.6),
        "second": ("script", 0.6),
        "last": ("script", 0.6),
        "other": WHITE,
        "capitals": False,
        "air": 0.045,
        "line": False,
        "sizes": {"tall": 0.265, "even": 0.23, "wide": 0.205},
    },
}
# The widest row, the smallest letters, as parts of the short side. The letters of a usual and of
# the longest phrase, and the height at which the words stand when nothing is in the way.
FORMS = {
    "tall": (0.84, 0.07, 20, 33, 0.66),
    "even": (0.8, 0.063, 20, 33, 0.74),
    "wide": (0.86, 0.06, 21, 36, 0.74),
}
MAX_WORDS = 8
# A phrase may be a little short or long, when it ends at a better place.
BREAKS = 1.3
# All phrases of a video have one size, so the eye knows it. It is a size that this part of the
# phrases cannot have, for example because of a long word, but not smaller than SMALLEST.
TOO_LONG, SMALLEST = 0.3, 0.66
# One phrase can be smaller than the size of the video, in these steps: when its place is small.
# The size is also not much more than that of the longest words, so those do not look small.
LONG_WORDS, LONGER = 0.05, 1.4
# Below MUCH everybody sees the change, so there it must have a strong reason.
STEPS, MUCH = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5), 0.8
# The other words are not larger than this part of the large one.
OTHERS = 0.7
# Under a big face the words may stand a little lower. The buttons of the apps start below this.
LOW_BOTTOM = {"tall": 0.835}
# The line: how high it is as a part of its width, how thick as a part of the large word, and the
# seconds until it is drawn. It is not drawn when it cannot be seen for this long after that.
LINE_HEIGHT, LINE_THICK, LINE_SECONDS, LINE_SEEN = 0.2, 0.04, 0.42, 0.15
# A marker is thicker than a pen, and its line has the color of the large word.
MARKER_THICK = 0.085
# "template you | can create": these words belong to the verb after them.
SUBJECTS = frozenset("you it that this there".split())
# These are never the end of a thought: "before we | began".
STARTERS = frozenset("we they he she i who a an the".split())
VERBS = frozenset(
    "can can't could will won't would should may might must do don't does doesn't did didn't have "
    "has had am are is was were want wanted need needed know knew think thought get got go went "
    "say said see saw make made take took feel felt like love just never always".split()
)
# The next words belong to these too: "a player whose ...", "a movie called ..."
OPENERS = frozenset("that whose which whether called what".split())
# Alone at the end these always wait for the next word: "so much | fun", "two | examples".
NEED_MORE = frozenset(
    "much many like either neither both such all always never still even only less least too "
    "one two three four five six seven eight nine ten hundred thousand million billion "
    "without whether than unless get getting gets got let lets let's been being".split()
)
DETERMINERS = frozenset(
    "a an the my your his her our their its this that these those some many most more every any no "
    "so very really much all two three four five".split()
)
COMMON = frozenset(
    "big small good bad new old great real same next last first whole other little long short high "
    "low full own simple easy hard best worst better worse huge tiny young free true main right "
    "wrong happy sad crazy amazing few several certain sure public private single double".split()
)
# What a word that describes the next one often looks like: biggest, famous, complicated, public.
DESCRIBES = re.compile(r"(est|ful|ous|ive|ic|al|ble|ed|ing|ant|ent|less|ary|ly|ish|ese|an)$")
# "hanging | out with my kid": a verb keeps the small word after it.
PARTICLES = frozenset("up out off down back away".split())
# Words that are long enough, but say little. They are never the large word.
DULL = frozenset(
    "since whether anything everything everyone someone somebody gets giving give gives given gave "
    "mean means meant right around sure well able called every same next whole both such able "
    "anyway though through being done kinda sorta whatever exact else ever almost rather quite let "
    "us tell told talk talking happen happens happened start starts started keep keeps kept "
    "become becomes became seem seems seemed has under over before after during until yet".split()
)
# What a word must weigh to be large. Without such a word, the phrase has one quiet size.
MATTERS = 0.0
# A place at which the words of one camera stand is left only when it is this much worse.
LEAVES = 3.0
# The steps of the color from top to bottom in the finished video.
BANDS = 14


def color_of(timeline: dict) -> str:
    """The color of the large word: what the user chose, or the usual one of this style."""
    return timeline.get("caption_color") or LOOKS[timeline["caption_style"]]["color"]


def _weigh(word: dict, last: bool) -> float:
    """How much a word matters here. The same as in "big and small", but with more dull words."""
    dull = captions._plain(word["text"]) in DULL
    return captions._weight(word, last) - (8 if dull else 0)


def _belongs(words: list[dict], last: int) -> float:
    """How much the word before this number needs the next one. More than captions.break_cost."""
    plain = [captions._plain(one["text"]) for one in words[max(0, last - 3) : last + 1]]
    left, right = plain[-2], plain[-1]
    if words[last - 1]["stop"]:
        return 0.0
    cost = 5 if left in SUBJECTS and right in VERBS else 0
    cost += 7 if left in STARTERS else 0
    cost += 3 if left in captions.OPEN_WORDS or left in OPENERS else 0
    cost += 4 if right == "of" else 0
    cost += 7 if left in NEED_MORE or left.isdigit() else 0
    # "having | a brainstorm", "take | a cue".
    cost += 3 if right in {"a", "an"} and (left.endswith("ing") or left in VERBS) else 0
    if right not in captions.SMALL_WORDS:
        # "a complicated | question", "so many fantastic | actors", "an incredibly talented | actor".
        describes = [word in COMMON or bool(DESCRIBES.search(word)) for word in plain]
        near = plain[-3:-2]
        opened = near and (near[0] in DETERMINERS or (describes[-3] and plain[0] in DETERMINERS))
        cost += (4.5 if describes[-2] else 1.5) if opened else 0
        cost += 3 if left.endswith("ly") and len(left) > 4 else 0
    return cost + (3.5 if right in PARTICLES and left not in captions.OPEN_WORDS else 0)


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
        weights = [_weigh(word, word is part[-1]) for word in part]
        cost = 0.014 * (letters - usual) ** 2 + (5 if len(part) == 1 else 0)
        cost += 7 * max(0, 1 - seconds) + 2 * max(0, seconds - 3.2)
        key = part[max(range(len(part)), key=lambda number: (weights[number], number))]
        if max(weights) > MATTERS:
            cost += 9 * max(0, captions.SHORTEST_BIG - (until - key["start"]))
        else:
            # Nothing here matters alone, so these words belong to others.
            cost += 4
        for word, after in zip(part, part[1:], strict=False):
            cost += 4 * word["stop"] + (4 if after["start"] - word["end"] > 0.6 else 0)
        return cost + BREAKS * (captions.break_cost(words, first, last) + _ends(words, last))

    def _ends(words: list[dict], last: int) -> float:
        return _belongs(words, last) if last < len(words) else 0.0

    found = captions.split(words, cost_of, MAX_WORDS)
    for phrase, after in zip(found, [*found[1:], None], strict=False):
        captions._give_time(phrase, after)
        said, late = phrase["words"], phrase["end"]
        for word in said:
            word["weight"] = _weigh(word, word is said[-1])
        strong = max(word["weight"] for word in said) > MATTERS
        for word in said:
            # A word that is gone at once is not the large one, when there is another one.
            short = 5 * max(0.0, 0.45 - (late - word["start"]))
            word["weight"] -= min(short, max(0.0, word["weight"] - 0.1)) if strong else 0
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
    # The last letter of a script goes into the space after it.
    space = (0.46 if name == "script" else 0.25) * size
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


def _halves(part: list[dict], most: int = 15) -> list[list[dict]]:
    """These words in one row, or in two when they are many."""
    letters = [len(word["text"]) + 1 for word in part]
    if len(part) < 3 or sum(letters) <= most:
        return [part] if part else []

    def cost(cut: int) -> float:
        # A row does not end with "the", just like a phrase.
        uneven = abs(sum(letters[:cut]) - sum(letters[cut:]))
        return uneven + 1.5 * max(0.0, captions.break_cost(part, 0, cut))

    cut = min(range(1, len(part)), key=cost)
    return [part[:cut], part[cut:]]


def _quiet(words: list[dict]) -> list[list[dict]]:
    """The rows of a phrase without a word that matters."""
    return _halves(words, 18)


def _parts(words: list[dict], look: dict) -> tuple[list, list, list]:
    """(rows before, the large row, rows after). A row is (words, letters, part of the size)."""
    weights = [captions._known_weight(word) for word in words]
    if max(weights) <= MATTERS:
        return [], _quiet(words)[0], [(part, *look["first"]) for part in _quiet(words)[1:]]
    key = max(range(len(words)), key=lambda number: (weights[number], number))

    first = key
    if key and sum(len(word["text"]) for word in words[:key]) == 1:
        # "I did": one letter alone in a row looks like a mistake.
        first = 0
    before, after = _halves(words[:first]), _halves(words[key + 1 :])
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
    quiet = max(captions._known_weight(word) for word in words) <= MATTERS
    letters, usual = look["key"], size
    if quiet:
        # No word here matters more than another, so all have the size of the other words.
        letters, share = look["first"]
        whole, size = size, max(least, round(share * size))
        key = [{**word, "text": _said(word, look)} for word in key]
    pad = round(widest)
    while True:
        middle = _row(key, letters, size, pad)
        if middle["width"] <= widest or size <= least:
            break
        size = max(least, min(size - 1, int(size * widest / middle["width"])))
    # A long word makes only itself smaller. The words around it keep the size of the video.
    beside = size if quiet else min(usual, OTHERS * size / share_of(look))

    def other(part: list[dict], name: str, share: float) -> dict:
        now = size if quiet else max(least, round(share * beside))
        said = [{**word, "text": _said(word, look)} for word in part]
        row = _row(said, name, now, pad)
        if row["width"] > widest:
            row = _row(said, name, max(12, int(now * widest / row["width"])), pad)
        return row

    above = [other(*part) for part in reversed(upper)]
    below = [other(*part) for part in lower]
    for word in middle["words"]:
        word["key"] = not quiet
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
        size = whole if quiet else size
        wide = min(max(under[1] - under[0], 1.7 * size), 1.1 * (right - left), widest)
        from_x = min(max(left, under[0] - 0.02 * size), max(left, right - wide))
        thick = MARKER_THICK if look["key"] == "marker" else LINE_THICK
        line = (from_x, bottom + 0.1 * size, wide, thick * size)
    placed = [{**word, "x": word["x"] - left, "y": word["y"] - top} for word in placed]
    block = {"words": placed, "width": right - left, "height": bottom - top, "line": None}
    if line:
        block["line"] = (line[0] - left, line[1] - top, *line[2:])
    return block


def share_of(look: dict) -> float:
    """How large the largest of the other words are, as a part of the large word."""
    return max(look[row][1] for row in ("first", "second", "last"))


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
    wide = max(1, round(0.08 * row["size"]))
    # A row never goes up or down so far that it looks like one row with the one before it.
    least = abs(level) + (0.5 * last["size"] if upward else 0.52 * row["size"])
    best = None
    for x in ways:
        at = round(x)
        first, stop = max(0, at), min(len(edge), at + len(ink))
        part, there = ink[first - at : stop - at], edge[first:stop]
        far = least
        for step in (-wide, -wide // 2, 0, wide // 2, wide):
            other = numpy.roll(there, step)
            gap = (part - other).max() if upward else (other - part).max()
            far = max(far, float(gap) + air)
        side = abs(x + row["width"] / 2 - (left + right) / 2)
        cost = far + 0.34 * side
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
    """A size, letters, color and a place for every word. The face stays free.

    While the camera stays the same, all phrases stand around the same point and have the same kind
    of color. Words that jump from side to side cannot be read.
    """
    look, kind, short = LOOKS[style], captions.kind_of(width, height), min(width, height)
    size, (wide, least, _, _, usual) = look["sizes"][kind], FORMS[kind]
    side, top, bottom = captions.EDGES[kind]
    box = (side * width, top * height, (1 - side) * width, bottom * height)
    widest, low_bottom = min(wide * short, box[2] - box[0]), LOW_BOTTOM.get(kind, bottom)
    changes = [one["new"] for one in seen if one.get("new") is not None]
    # The pictures were looked at about three times a second, up to the end of the edit.
    ends = max((one["at"] for one in seen), default=0.0) + 0.34

    def blocks(words: list[dict], drawn) -> list[tuple]:
        """This phrase in each size: (what a small size costs, block, height with the line)."""
        sizes = []
        for scale in STEPS:
            now = round(scale * usual_size * short)
            block = _block(words, look, now, widest, round(least * short))
            tall = block["height"]
            if drawn and block["line"]:
                tall = block["line"][1] + LINE_HEIGHT * block["line"][2]
            sizes.append((3 * (1 - scale) + 4 * max(0.0, MUCH - scale), block, tall))
        return sizes

    shots, fits = [], []
    for phrase in found:
        for shot in captions._shots(phrase, changes):
            now = captions._during(shot, seen)
            head = captions._head(shot, seen, width, height)
            drawn = _line_of(phrase, shot, ends)
            if max(captions._known_weight(word) for word in shot["words"]) > MATTERS:
                whole = _block(
                    shot["words"], look, round(size * short), widest, round(least * short)
                )
                large = max(word["size"] for word in whole["words"] if word.get("key"))
                high = max(top * height, (head["below"] or head["chin"]) if head else 0)
                room = (low_bottom * height - high) / whole["height"]
                fits.append(min(1.0, large / round(size * short), room))
            shots.append(
                {
                    "phrase": phrase,
                    "shot": shot,
                    "now": now,
                    "head": head,
                    "free": _free(now, head, width, height),
                    "drawn": drawn,
                    "drawn_words": shot["words"],
                    "camera": sum(at <= shot["start"] + 0.05 for at in changes),
                }
            )
    fits.sort()
    longest = LONGER * fits[int(LONG_WORDS * len(fits))] if fits else 1.0
    often = fits[int(TOO_LONG * len(fits))] if fits else 1.0
    usual_size = size * max(SMALLEST, min(1.0, often, longest))
    for one in shots:
        one["sizes"] = blocks(one.pop("drawn_words"), one["drawn"])
        # More room under a big face.
        one["bottom"] = (low_bottom if one["head"] else bottom) * height
    result, known = [], []
    for camera in sorted({one["camera"] for one in shots}):
        here = [one for one in shots if one["camera"] == camera]
        point = _point(here, box, usual * height, known)
        for one in here:
            if known[-1][3]:
                one["sizes"] = one["sizes"][_off_title(one, box, point)[1] :]
            one["spot"] = _at_point(one, box, point)
        dark = _is_dark(here)
        for one in here:
            result += _put(one, look, color, style, dark, width, height)
    return result


def _free(now: list[dict], head: dict | None, width: int, height: int):
    """The map of free places, and in it what looks like text on the clothes of a person."""
    import numpy

    free = captions._Free(now, head is not None, width, height)
    texts = numpy.diff(numpy.diff(free.texts, axis=0), axis=1)
    shirt = numpy.zeros_like(texts)
    if head and head["below"] is None:
        # Under the face, where the clothes, the hands and a microphone are.
        half = 0.95 * (head["right"] - head["left"])
        sides = head["center"] - half, head["center"] + half
        y0, y1, x0, x1 = free.cells((sides[0], head["chin"], sides[1], height))
        shirt[y0:y1, x0:x1] = texts[y0:y1, x0:x1]
        # A name or a title stands still, also when the person moves. It is not on the clothes.
        still = numpy.zeros_like(texts)
        for one in now:
            here = numpy.zeros_like(texts)
            for left, top, right, bottom in one.get("lines", ()):
                air = 0.7 * (bottom - top)
                area = (left * width, (top - air) * height, right * width, (bottom + air) * height)
                y0, y1, x0, x1 = free.cells(area)
                here[y0:y1, x0:x1] = 1
            still += here
        shirt[still >= max(1, 0.3 * len(now))] = 0
    free.shirt = numpy.pad(shirt, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return free


def _trouble(free, area: tuple) -> float:
    """What these words would cover: a face, text or much detail. 0 is a free place."""
    y0, y1, x0, x1 = free.cells(area)
    face = free.share(free.faces, area) * (y1 - y0) * (x1 - x0)
    cost = free.share(free.cost, area) + 5 * free.share(free.texts, area)
    # A pattern or a print on a shirt looks like text, but words may stand on it.
    cost -= (captions.TEXT_COST + 5) * free.share(free.shirt, area)
    return cost + free.face_weight * face + min(0.25, 100 * face)


def _stand(one: dict, step: int, box: tuple, point: tuple) -> tuple[float, float, float]:
    """(cost, x, y) of a phrase of this size at this point, or as near to it as it can be."""
    small, block, tall = one["sizes"][step]
    left, top, right, bottom = box
    free, head, wide = one["free"], one["head"], block["width"]
    x = min(max(point[0] - wide / 2, left), max(left, right - wide))
    start, tight = top, 0.0
    if head and free.width > free.height:
        # In a wide picture the words may also stand beside the face.
        beside = x > head["right"] + head["hair"] or x + wide < head["left"] - head["hair"]
        head = None if beside else head
    if head:
        if (head["below"] or head["chin"]) + tall > bottom:
            bottom = one["bottom"]
        # Not higher than the chin. A face that fills the picture leaves no other place.
        chin = (head["below"] or head["chin"]) + 0.01 * free.height
        start = min(max(top, chin), bottom - tall)
        # Too high for the room under the face: smaller words are better than words on the chin.
        tight = 34 * max(0.0, chin - start) / free.height
    y = min(max(point[1] - tall / 2, start), max(start, bottom - tall))
    far = abs(x + wide / 2 - point[0]) / free.width + abs(y + tall / 2 - point[1]) / free.height
    return small + tight + 1.5 * far + _trouble(free, (x, y, x + wide, y + tall)), x, y


def _off_title(one: dict, box: tuple, point: tuple) -> tuple[float, int]:
    """(cost, size) for a phrase beside a big title: rather a little smaller than on its letters."""
    found = []
    for step in range(min(3, len(one["sizes"]))):
        cost, x, y = _stand(one, step, box, point)
        block, tall = one["sizes"][step][1:]
        area = x, y, x + block["width"], y + tall
        found.append((cost + 9 * one["free"].share(one["free"].texts, area), step))
    return min(found)


def _point(here: list[dict], box: tuple, usual: float, known: list) -> tuple[float, float]:
    """The point around which all phrases of this camera stand: good for all of them together."""
    left, top, right, bottom = box
    free, heads = here[0]["free"], [one["head"] for one in here if one["head"]]
    centers = sorted(head["center"] for head in heads)
    chins = sorted(head["below"] or head["chin"] for head in heads)
    center = centers[len(centers) // 2] if heads else (left + right) / 2
    chin = chins[len(chins) // 2] if heads else None
    # In a wide picture there is room beside a person too.
    pull = 4 if free.height > free.width else 2.2
    # A camera that was there before: the words go back to the same place.
    before = [
        point
        for was, low, point, _ in known
        if (low is None) == (chin is None)
        and abs(was - center) < 0.08 * free.width
        and (chin is None or abs(low - chin) < 0.08 * free.height)
    ]
    across = [left + (right - left) * step / 16 for step in range(1, 16)] + [center]
    down = [top + (bottom - top) * step / 20 for step in range(1, 20)] + [usual]
    # A very large title, like the name of a series, and nobody in the picture.
    blocked = not heads and any(look.get("titles") for one in here for look in one["now"])
    # Words that had to leave their place for a title do not take the next ones with them.
    height = next((one[2][1] for one in reversed(known) if not one[3]), usual)
    best = None
    for point in [(x, y) for x in across for y in down] + before[-1:]:
        # One difficult phrase must not decide for all the others, so more than 2 counts less.
        costs = [0.0 if blocked else _stand(one, 0, box, point)[0] for one in here]
        cost = sum(min(one, 2 + 0.3 * (one - 2)) for one in costs) / len(costs)
        cost += (
            pull * abs(point[0] - center) / free.width + 0.9 * abs(point[1] - usual) / free.height
        )
        cost -= 0.25 if point in before else 0
        # Also after a change of the camera the words stay at the same height, if they can.
        cost += (0.5 if blocked else 1.2) * abs(point[1] - height) / free.height if known else 0
        if blocked:
            # A place without any letters is better than one near the usual place.
            cost += sum(_off_title(one, box, point)[0] for one in here) / len(here)
            # Around a title there can be room on both sides. Stay on one.
            cost += 1.2 * abs(point[0] - known[-1][2][0]) / free.width if known else 0
        if best is None or cost < best[0] - 1e-9:
            best = cost, point
    known.append((center, chin, best[1], blocked))
    return best[1]


def _at_point(one: dict, box: tuple, point: tuple) -> tuple:
    """(block, x, y) of a phrase: at the point, smaller at the point, or somewhere else."""
    best = None
    for step in range(len(one["sizes"])):
        cost, x, y = _stand(one, step, box, point)
        if best is None or cost < best[0]:
            best = cost, one["sizes"][step][1], x, y
        if cost - one["sizes"][step][0] < 0.5:
            break
    if best[0] < LEAVES:
        return best[1:]
    left, top, right, bottom = box
    for step in (0, 2):
        for x in range(1, 12):
            for y in range(1, 16):
                other = left + (right - left) * x / 12, top + (bottom - top) * y / 16
                cost, at_x, at_y = _stand(one, step, box, other)
                # It must be much better, because the words jump there and back.
                cost += LEAVES * 0.6 + abs(other[0] - point[0]) / one["free"].width
                cost += abs(other[1] - point[1]) / one["free"].height
                if cost < best[0]:
                    best = cost, one["sizes"][step][1], at_x, at_y
    return best[1:]


def _all_pale(one: dict) -> bool:
    """True when every word of this phrase has a light place behind it, so dark letters are good."""
    block, x, y = one["spot"]
    for word in block["words"]:
        high = y + word["y"] - 0.72 * word["size"]
        area = (x + word["x"], high, x + word["x"] + word["width"], y + word["y"])
        if one["free"].share(one["free"].pales, area) < 0.9:
            return False
    return True


def _is_dark(here: list[dict]) -> bool:
    """Dark letters for this camera: only when every phrase has a light place. So white and dark words
    never change places while the picture stays the same."""
    return all(_all_pale(one) for one in here)


def _put(one, look, color, style, dark, width, height) -> list[dict]:
    """The words of a phrase with everything that the video and the player need."""
    (block, x, y), phrase, shot = one["spot"], one["phrase"], one["shot"]
    result = []
    for word in block["words"]:
        if word["start"] >= shot["end"]:
            continue
        here = {**word, "x": word["x"] + x, "y": word["y"] + y, "dark": dark}
        here |= {"start": max(word["start"], shot["start"]), "until": shot["end"]}
        here["still"] = shot["start"] > phrase["start"] and word["start"] < shot["start"]
        here["light"] = captions._light(here, one["now"], width, height)
        large = word.get("key", False)
        here["ink"] = list(COLORS[color][dark] if large else (INK, INK) if dark else look["other"])
        here["glow"] = bool(large and style == "magazine" and not dark)
        here["key"], here["path"] = large, None
        result.append(here)
    if one["drawn"] and block["line"]:
        ink = INK if dark else "#FFFFFF"
        if style == "marker":
            ink = COLORS[color][dark][0]
        result.append(_drawn(block["line"], x, y, one["drawn"], shot["end"], dark, ink))
    return result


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


def _drawn(
    line: tuple, x: float, y: float, when: tuple, until: float, dark: bool, ink: str
) -> dict:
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
    entry = {"text": "", "font": "line", "start": when[0], "until": until, "x": left, "width": wide}
    entry |= {"y": top + 0.75 * size, "size": size, "light": 0.0, "dark": dark, "still": False}
    return {**entry, "ink": [ink, ink], "glow": False, "key": False, "path": path}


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
        thick, soft = size * (0.014 + 0.036 * much), size * (0.05 + 0.02 * much)
        clear = f"&H{round(255 * (0.55 - 0.45 * much)):02X}&"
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
