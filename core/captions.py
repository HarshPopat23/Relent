"""The caption style "big and small": white words of two sizes, some above the face, some below it.

Three steps, and no AI model: split the speech into short phrases, give every word a size and a
place that keeps the face free, and write it as an ASS file that FFmpeg draws on the video.
"""

import filecmp
import math
import re
import shutil
from functools import lru_cache
from pathlib import Path

FONT_FILE = Path(__file__).with_name("fonts") / "InterDisplay-SemiBold.otf"
FONT_NAME = "Inter Display SemiBold"
# Letters stand closer together than usual, as a part of their size.
TRACKING = -0.045
MAX_WORDS, MAX_LETTERS = 10, 42
# A phrase stays a little after its last word, and never disappears for a short pause.
HOLD_SECONDS, SHORT_PAUSE = 0.5, 0.7
SHORTEST_PHRASE = 0.84
# The big word is seen for at least this long. For that, it may come a little before it is said,
# and the next phrase a little late. Nobody notices such small steps.
SHORTEST_BIG = 0.6
EARLY_SECONDS, LATE_SECONDS = 0.22, 0.18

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
    "things something anything stuff lot lots way literally actually basically probably maybe even still "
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


# With "to" after them, these words wait for the next verb: "get to hang", "want to know".
BEFORE_TO = frozenset(
    "get gets got getting go going want wants wanted need needs needed have has had like likes try "
    "tries tried trying able used love supposed about how what where when".split()
)


# "over the summer", "with my son": this word starts something and stays with the next one.
BEFORE_NOUN = frozenset(
    "over under up down out off about around through after before during between behind without "
    "within against across near since until onto toward towards along past inside outside".split()
)
NOUN_STARTS = frozenset(
    "the a an my your his her our their this that these those its it me him us them you".split()
)
# "up to these days", "hanging out with my son": the small word may end a phrase, but not like this.
SMALL_PARTS = frozenset("up out down off back over away on in".split())
JOINS = frozenset("to of with for from at into".split())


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


def _stays(words: list[dict], last: int) -> float:
    """The second at which words that end before this number leave the picture."""
    end = max(word["end"] for word in words[:last])
    if last < len(words) and words[last]["start"] - end < SHORT_PAUSE:
        return words[last]["start"]
    return end + HOLD_SECONDS


def _weights(part: list[dict], until: float) -> list[float]:
    """How much each word matters. A word that is gone at once cannot be the big one."""
    return [
        _weight(word, word is part[-1]) - 5 * max(0.0, 0.45 - (until - word["start"]))
        for word in part
    ]


def _loudest(part: list[dict]) -> int:
    """Number of the word that matters most, whatever its time is. Of equal words, the last."""
    weights = [_weight(word, word is part[-1]) for word in part]
    return max(range(len(part)), key=lambda number: (weights[number], number))


def break_cost(words: list[dict], first: int, last: int) -> float:
    """How bad it is when a phrase starts at first and ends before last. Every style uses this."""
    if last == len(words):
        return 0.0
    part, cost = words[first:last], 0.0
    left, right = _plain(part[-1]["text"]), _plain(words[last]["text"])
    cost += 5 if left in OPEN_WORDS else 0
    if right == "to" and left in BEFORE_TO:
        # "want to be" is better than a very long phrase, but "get" alone means nothing.
        cost += 2.5 if left in {"want", "wants", "wanted", "like", "need", "needs"} else 5
    cost += 6 if left in BEFORE_NOUN and right in NOUN_STARTS else 0
    cost += 4 if left in SMALL_PARTS and right in JOINS else 0
    names = part[-1]["text"][:1], words[last]["text"][:1]
    if all(letter.isupper() for letter in names) and left != "i" and not part[-1]["stop"]:
        # "Daniel Radcliffe" is one name.
        cost += 5
    # "a lot of papers" stays together.
    cost += 4 if right == "of" else 0
    if last - first > 1 and _plain(part[-2]["text"]) in {"a", "an", "the", "this", "that"}:
        # "a big" waits for its noun, but "the team and" may end at "team".
        cost += 0 if right in SMALL_WORDS or part[-1]["stop"] else 2.5
    cost -= 2 if part[-1]["stop"] or words[last]["start"] - part[-1]["end"] > 0.35 else 0
    # A new part of the sentence often starts with a small word: "and", "of", "to".
    cost -= 1 if right in OPEN_WORDS else 0
    return cost


def _phrase_cost(words: list[dict], first: int, last: int) -> float:
    """How bad words[first:last] would be as one phrase. Less is better."""
    part = words[first:last]
    count, letters = len(part), len(" ".join(word["text"] for word in part))
    if count > 1 and (count > MAX_WORDS or letters > MAX_LETTERS):
        return math.inf
    until = _stays(words, last)
    seconds = until - part[0]["start"]
    # Someone who talks fast says more words in the same time.
    usual = min(7.5, max(5.0, 1.35 * count / max(seconds, 0.1)))
    cost = 0.3 * (count - usual) ** 2 + (2 if count == 1 else 0) + 0.3 * max(0, letters - 34)
    cost += 6 * max(0, 1 - seconds) + 2 * max(0, seconds - 3.2)
    # The big word needs time. When the phrase ends right after it, only a small shift helps.
    key = part[_loudest(part)]
    cost += 9 * max(0, SHORTEST_BIG - (until - key["start"]))
    cost += 1.5 if max(_weights(part, until)) <= 0 else 0
    for word, after in zip(part, part[1:], strict=False):
        cost += 4 * word["stop"] + (4 if after["start"] - word["end"] > 0.6 else 0)
    return cost + break_cost(words, first, last)


def split(words: list[dict], cost_of, most: int) -> list[dict]:
    """The phrases with the least cost in all, and no word before the word that it follows.

    cost_of(words, first, last): how bad these words would be as one phrase. most: words in one.
    """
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
                    (best[first][0] + cost_of(run, first, last), first)
                    for first in range(max(0, last - most), last)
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


def phrases(words: list[dict]) -> list[dict]:
    """Split the speech into phrases of about five words, where a speaker would also breathe."""
    found = split(words, _phrase_cost, MAX_WORDS)
    for phrase, after in zip(found, [*found[1:], None], strict=False):
        _give_time(phrase, after)
        for word, weight in zip(
            phrase["words"], _weights(phrase["words"], phrase["end"]), strict=True
        ):
            word["weight"] = weight
    return found


def _give_time(phrase: dict, after: dict | None) -> None:
    """Let the big word come a little earlier, and the next phrase a little later, when needed."""
    words = phrase["words"]
    key = _loudest(words)
    short = max(
        SHORTEST_BIG - (phrase["end"] - words[key]["start"]),
        SHORTEST_PHRASE - (phrase["end"] - phrase["start"]),
    )
    if short <= 0:
        return
    if after is None or after["start"] > phrase["end"] + 0.01:
        # There is a pause, so nothing has to move.
        room = after["start"] - phrase["end"] if after else short
        phrase["end"] += min(short, room)
        short = SHORTEST_BIG - (phrase["end"] - words[key]["start"])
    if short <= 0:
        return
    late = 0.0
    if after:
        # The next phrase keeps its own big word long enough.
        spare = after["end"] - after["start"] - SHORTEST_PHRASE
        late = min(LATE_SECONDS, short * 0.45, max(0.0, spare))
        begins = max(after["start"], phrase["end"]) + late
        phrase["end"] = after["start"] = begins
        for number, word in enumerate(after["words"]):
            word["start"] = max(word["start"], begins + 0.04 * number)
            word["end"] = max(word["end"], word["start"])
    early = min(EARLY_SECONDS, short - late)
    # Every word before it stays before it. The first word of the phrase never moves.
    if key:
        begins = max(words[key]["start"] - early, phrase["start"] + 0.06 * key)
        words[key]["start"] = min(words[key]["start"], begins)
        for number in range(key - 1, 0, -1):
            words[number]["start"] = min(words[number]["start"], words[number + 1]["start"] - 0.04)


def _weight(word: dict, last: bool) -> float:
    """How much a word matters. A long word, a number, a name and the last word count more."""
    text = word["text"]
    plain = _plain(text)
    weight = min(len(plain), 9) * 0.5 + (1 if last else 0)
    weight += 4 if re.search(r"\d", text) else 0
    weight += 2 if text.strip("\u201c(")[:1].isupper() and plain not in SMALL_WORDS else 0
    return weight - (6 if plain in SMALL_WORDS else 3 if plain in WEAK_WORDS else 0)


# Words on a sign or a logo cannot be read, and the sign cannot be read either.
TEXT_COST = 7.0
# A place that disturbs more than this is not used when there is another one.
TOO_BAD = 0.55


# A split of a phrase that costs more than this looks wrong, so all its words stand together.
NO_SPLIT = 5.0


def _known_weight(word: dict) -> float:
    return word["weight"] if "weight" in word else _weight(word, False)


def _rows(words: list[dict]) -> list[tuple[bool, list[dict]]]:
    """Give the words rows: (is big, words). The word that matters most is in the big row."""
    if not words:
        return []
    weights = [_known_weight(word) for word in words]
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


def _upper_words(words: list[dict]) -> list[int]:
    """How many of the first words can stand above, best first. The rest stands below."""
    count = len(words)
    if count < 3:
        return []
    weights = [_known_weight(word) for word in words]

    def cost(cut: int) -> float:
        letters = len(" ".join(word["text"] for word in words[:cut]))
        left, right = _plain(words[cut - 1]["text"]), _plain(words[cut]["text"])
        result = 1.2 * abs(cut - count * 0.4) + max(0, letters - 12)
        result += 2.5 if left in OPEN_WORDS else 0
        result += 2.5 if left in BEFORE_TO and right == "to" else 0
        result -= 1.5 if words[cut - 1]["stop"] else 0
        # One small word alone, such as "to" or "from", says nothing. Below, it is the same.
        result += 6 if cut == 1 and weights[0] <= 0 else 0
        result += 3 if max(weights[cut:]) <= 0 else 0
        # The word that matters most belongs below, where the eye goes last.
        return result + (2 if max(weights[:cut]) > max(weights[cut:]) else 0)

    good = {cut: value for cut in range(1, count) if (value := cost(cut)) < NO_SPLIT}
    return sorted(good, key=good.get)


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


def _stack(words: list[dict]) -> list[list[dict]]:
    """One word in each row. A word of one letter goes with its neighbour: "I laugh", "a big"."""
    rows, alone = [], []
    for word in words:
        if len(_plain(word["text"])) == 1:
            alone.append(word)
            continue
        rows.append([*alone, word])
        alone = []
    if alone:
        rows = [*rows[:-1], [*rows[-1], *alone]] if rows else [alone]
    return rows


def _block(
    words: list[dict],
    small: int,
    big: int,
    widest: float,
    turn: int,
    form: str = "mixed",
    side: str = "",
) -> dict:
    """Rows of big and small words, close together. It starts at 0, 0.

    form: "mixed" (big and small rows), "line" (one row) or "stack" (one word in each row).
    side: all rows end at this side. Without it, small rows change sides.
    """
    if max(_known_weight(word) for word in words) <= 0:
        # No word here matters more than another, so nothing is big.
        big = round((small + big) / 2)
        form = "line" if form == "mixed" else form
    if form == "line":
        parts = [(True, words)]
    elif form == "stack":
        parts = [(True, row) for row in _stack(words)]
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
    first = drawn[:middle]
    for number, row in enumerate(drawn):
        # Small rows go to the left or right end of the big one, not to the middle.
        right = (turn + (number > middle)) % 2 if not side else side == "right"
        if not side and number < middle and row["width"] < 0.4 * total:
            # A short word before the big one starts where the eye starts to read.
            right = 0
        # Small rows that follow each other start at the same place. Else a new row would begin
        # far away from the word before it.
        together = first if number < middle else drawn[middle + 1 :]
        own = max((one["width"] for one in together), default=0) if number != middle else 0
        x = (total - max(own, row["width"])) * right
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
    # The picture at the end shows where the head moves, but not when it is of another camera.
    start, end = phrase["start"], phrase["end"]
    now = [
        one
        for one in seen
        if start <= one["at"] <= end and (one["at"] < end - 0.01 or one.get("new") is None)
    ]
    middle = (phrase["start"] + phrase["end"]) / 2
    return now or sorted(seen, key=lambda one: abs(one["at"] - middle))[:1]


def _people(now: list[dict]) -> list[list[tuple]]:
    """The faces that matter in each picture, biggest first. In a crowd, nobody matters."""
    with_face = [one["faces"] for one in now if one["faces"]]
    if not with_face or len(with_face) * 4 < len(now):
        return []
    tall = sorted(faces[0][3] - faces[0][1] for faces in with_face)[len(with_face) // 2]
    count = sorted(len(faces) for faces in with_face)[len(with_face) // 2]
    if tall < 0.075 or (count >= 4 and tall < 0.2):
        return []
    # Someone much smaller stands in the background.
    return [[face for face in faces if face[3] - face[1] >= 0.6 * tall] for faces in with_face]


def _head(phrase: dict, seen: list[dict], width: int, height: int) -> dict | None:
    """The space in pixels that the faces use while this phrase is shown, or None without a face.

    hair and crown: how far the hair goes beside and above the face that was found.
    """
    people = [faces for faces in _people(_during(phrase, seen)) if faces]
    if not people:
        return None
    boxes = [face for faces in people for face in faces]
    middle = sorted((faces[0][0] + faces[0][2]) / 2 for faces in people)
    alone = max(len(faces) for faces in people) == 1
    return {
        "left": min(box[0] for box in boxes) * width,
        "right": max(box[2] for box in boxes) * width,
        "top": min(box[1] for box in boxes) * height,
        "chin": max(box[3] + 0.06 * (box[3] - box[1]) for box in boxes) * height,
        "hair": 0.4 * max(box[2] - box[0] for box in boxes) * width,
        "crown": 0.38 * max(box[3] - box[1] for box in boxes) * height,
        # With several people, the words may also stand between them.
        "below": min(box[3] for box in boxes) * height if not alone else None,
        "center": (middle[len(middle) // 2] if alone else 0.5) * width,
    }


class _Free:
    """Finds a free place for a block of words: no face, no text, few lines, one kind of light."""

    def __init__(self, now: list[dict], people: bool, width: int, height: int):
        import numpy

        self.width, self.height = width, height
        rows, columns = now[0]["light"].shape if now else (32, 32)
        self.rows, self.columns = rows, columns
        faces, busy = numpy.zeros((rows, columns)), numpy.zeros((rows, columns))
        light, text = numpy.zeros((rows, columns)), numpy.zeros((rows, columns))
        low, high = numpy.ones((rows, columns)), numpy.zeros((rows, columns))
        texts = numpy.zeros((rows, columns))
        tall = min((face[3] - face[1] for faces in _people(now) for face in faces), default=0)
        for one in now:
            here = numpy.zeros((rows, columns))
            for left, top, right, bottom in one["faces"]:
                y0, y1 = int(max(0, top) * rows), math.ceil(min(1, bottom) * rows)
                x0, x1 = int(max(0, left) * columns), math.ceil(min(1, right) * columns)
                # People in the background count too, but much less than who it is about.
                value = 1.0 if bottom - top >= tall else 0.12
                here[y0:y1, x0:x1] = value / max(1, (y1 - y0) * (x1 - x0))
            faces = numpy.maximum(faces, here)
            busy = numpy.maximum(busy, one["busy"] / 255.0)
            text += one["text"] / 255.0 / len(now)
            texts = numpy.maximum(texts, one["text"] / 255.0)
            shine = one["light"] / 255.0
            light += shine / len(now)
            low, high = numpy.minimum(low, shine), numpy.maximum(high, shine)
        # Text that moves, like a sheet in a hand, is in every place for a short time only.
        text = (text + texts) / 2
        # On a slide most of the picture is empty, and its lines and letters are the content.
        empty = float((busy < 0.03).mean())
        self.slide = 0.0 if people else min(1.0, max(0.0, empty - 0.45) / 0.2)
        # Dark letters need a place that is light all the time, white ones a place that is not.
        self.pale, self.shine = low > 0.5, (high > 0.55).astype(float)
        cost = 0.15 * light * (1 - self.slide) + (1.2 + 40 * self.slide) * busy
        cost += TEXT_COST * text

        def table(values):
            return numpy.pad(values.astype(float), ((1, 0), (1, 0))).cumsum(0).cumsum(1)

        self.faces, self.cost = table(faces), table(cost)
        self.pales, self.shines, self.texts = table(self.pale), table(self.shine), table(text)
        self.face_weight = 12.0 if people else 1.5
        self.taken: list[tuple] = []

    def cells(self, box: tuple) -> tuple[int, int, int, int]:
        """First and last row and column of the map that a place in pixels touches."""
        left, top, right, bottom = box
        x0 = min(self.columns - 1, max(0, int(left / self.width * self.columns)))
        x1 = min(self.columns, max(x0 + 1, math.ceil(right / self.width * self.columns)))
        y0 = min(self.rows - 1, max(0, int(top / self.height * self.rows)))
        y1 = min(self.rows, max(y0 + 1, math.ceil(bottom / self.height * self.rows)))
        return y0, y1, x0, x1

    def share(self, table, box: tuple) -> float:
        """The mean of a map in this place."""
        y0, y1, x0, x1 = self.cells(box)
        total = table[y1, x1] - table[y0, x1] - table[y1, x0] + table[y0, x0]
        return float(total) / ((y1 - y0) * (x1 - x0))

    def dark(self, box: tuple) -> bool:
        """True when dark letters are better in this place."""
        return self.share(self.pales, box) >= 0.9

    def bad(self, box: tuple) -> float:
        """How much a block in this place would disturb. 0 is a free place."""
        y0, y1, x0, x1 = self.cells(box)
        cost = self.share(self.cost, box)
        face = self.share(self.faces, box) * ((y1 - y0) * (x1 - x0))
        # Also a corner of a letter on a face looks wrong.
        cost += self.face_weight * face + min(0.25, 100 * face)
        # Half on a white wall and half on a dark jacket: no color can be read well there.
        # Dark letters have no shadow that helps, so they need a place without a dark corner.
        pale = self.share(self.pales, box)
        cost += (4 if pale < 0.5 else 10) * min(1 - pale, self.share(self.shines, box))
        for left, top, right, bottom in self.taken:
            wide = min(right, box[2]) - max(left, box[0])
            high = min(bottom, box[3]) - max(top, box[1])
            cost += 5 if wide > 0 and high > 0 else 0
        return cost

    def best(self, block: dict, area: tuple, wish: tuple) -> tuple[float, float, float]:
        """(cost, x, y) of the best place in this area, not far from the place that was wished."""
        left, top, right, bottom = area
        wide, high = block["width"], block["height"]

        def cost(x: float, y: float) -> float:
            far = abs(x - wish[0]) / self.width + abs(y - wish[1]) / self.height
            return self.bad((x, y, x + wide, y + high)) + (1.3 - 0.8 * self.slide) * far

        steps = 12
        places = [
            (left + (right - left - wide) * across / steps, top + room * down / steps)
            for room in [max(0.0, bottom - top - high)]
            for across in range(steps + 1)
            for down in range(steps + 1)
        ]
        found = min((cost(x, y), x, y) for x, y in places)
        # When the wished place is as good, take it, so that words do not move without a reason.
        wished = cost(*wish)
        return (wished, *wish) if wished <= found[0] + 0.02 else found


def kind_of(width: int, height: int) -> str:
    """A tall, wide or nearly square picture. Each has its own sizes and edges."""
    return "tall" if height > 1.2 * width else "wide" if width > 1.2 * height else "even"


def _above(
    words, head, small, big, widest, box, turn, last_side, free
) -> tuple[str, list[dict], float] | None:
    """Put the first words above the head, or beside it. None when there is no good place."""
    left, top, right, bottom = box
    air = 0.015 * (bottom - top)
    middle = (head["top"] + head["chin"]) / 2
    best = None
    # In a wide picture there is room, so words that would get tiny go below instead.
    loud = 0 if kind_of(free.width, free.height) == "tall" else 0.6 * big
    # Only a tall picture is so narrow that every word needs its own row.
    narrow = "stack" if kind_of(free.width, free.height) == "tall" else "line"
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
            # Beside a face, the rows of a stack end at the side of the face.
            near = {"left": "right", "right": "left"}.get(side, "")
            for form in ("mixed", "line" if side == "above" else narrow):
                end = near if form == "stack" else ""
                block = _block(words, small, big, min(widest, x1 - x0), turn, form, end)
                scale = min(1.0, (x1 - x0) / block["width"], (y1 - y0) / block["height"])
                if scale < 1:
                    sizes = int(small * scale), int(big * scale)
                    block = _block(words, *sizes, min(widest, x1 - x0), turn, form, end)
                sizes = [word["size"] for word in block["words"]]
                if min(sizes) < least * small or max(sizes) < loud:
                    continue
                if block["height"] > y1 - y0 + 2:
                    continue
                # Words that jump from side to side are hard to read, so the last side counts more.
                score = sum(sizes) / len(sizes) + 0.5 * max(sizes)
                score *= 1.25 if side == last_side else 1.1 if side == "above" else 1
                score *= 0.8 if form == "stack" and len(words) > 1 else 1
                spare = max(0.0, x1 - x0 - block["width"])
                if side == "above":
                    # Not in the middle: a little to the side with more room.
                    to_left = head["center"] - left > right - head["center"]
                    x = x0 + spare * (0.22 if to_left else 0.78)
                    y = max(y0, y1 - block["height"] - 0.12 * (y1 - y0))
                else:
                    x = x1 - block["width"] - spare * 0.25 if side == "left" else x0 + spare * 0.25
                    y = min(max(y0, middle - block["height"] * 0.75), y1 - block["height"])
                area = _box_of(block, x, y)
                placed = [{**word, "block": area} for word in _moved(block, x, y)]
                # A dark, quiet place is best. A logo or a lamp is light.
                bad = free.bad((x, y, x + block["width"], y + block["height"]))
                if bad > 1.2:
                    continue
                score *= 1 - min(0.7, 0.9 * bad)
                if best is None or score > best[0]:
                    best = (score, side, placed, bad)
        if best:
            return best[1:]
    return None


def place(found: list[dict], seen: list[dict], width: int, height: int) -> list[dict]:
    """Give every word of every phrase a size and a place in pixels. Faces stay free."""
    kind, short = kind_of(width, height), min(width, height)
    small, big = (round(part * short) for part in SIZES[kind][:2])
    widest = SIZES[kind][2] * short
    side_edge, top_edge, bottom_edge = EDGES[kind]
    box = (side_edge * width, top_edge * height, (1 - side_edge) * width, bottom_edge * height)
    last_side, result = "", []
    changes = [one["new"] for one in seen if one.get("new") is not None]
    for number, phrase in enumerate(found):
        old = None
        for shot in _shots(phrase, changes):
            words, now = shot["words"], _during(shot, seen)
            head = _head(shot, seen, width, height)
            free = _Free(now, head is not None, width, height)
            if old and _still_good(old, free):
                placed = old
            else:
                rules = small, big, widest, box, number % 2
                placed, last_side = _arrange(words, head, free, rules, last_side)
            old = placed
            for word in placed:
                here = {**word, "start": max(word["start"], shot["start"]), "until": shot["end"]}
                if word["start"] >= shot["end"]:
                    continue
                # A word that was there before the camera changed does not come in again.
                here["still"] = shot["start"] > phrase["start"] and word["start"] < shot["start"]
                here["light"] = _light(word, now, width, height)
                here["dark"] = free.dark(word["block"])
                del here["block"]
                result.append(here)
    return result


def _shots(phrase: dict, changes: list[float]) -> list[dict]:
    """The phrase, in one part for each camera shot. Every part gets its own place."""
    start, end, words = phrase["start"], phrase["end"], phrase["words"]
    # A moment earlier than the new picture, so that not even one picture has the old words.
    inside = [at - 0.01 for at in changes if start + 0.02 < at - 0.01 < end - 0.02]
    if inside and inside[0] - start <= 0.3 and end - inside[0] >= SHORTEST_BIG:
        # Wait for the new picture. Words that jump at once cannot be read.
        start = inside.pop(0)
        words = [{**word, "start": max(word["start"], start)} for word in words]
    if inside and end - inside[-1] < 0.45:
        loud = max(words, key=_known_weight)
        said = max(word["start"] for word in words)
        short = end - inside[-1] < 0.3
        if max(said + 0.2, loud["start"] + (0.25 if short else 0.5)) <= inside[-1]:
            # Everything was said and read, so the words do not stay for the next camera.
            end = inside.pop()
    # Every new picture gets its own places, also a short one. Old places can be on a face there.
    parts = [start, *inside]
    return [
        {"start": first, "end": last, "words": words}
        for first, last in zip(parts, [*parts[1:], end], strict=True)
    ]


def _still_good(placed: list[dict], free: _Free) -> bool:
    blocks = {word["block"] for word in placed}
    return all(free.bad(block) < 0.35 and free.share(free.texts, block) < 0.02 for block in blocks)


def _box_of(block: dict, x: float, y: float) -> tuple:
    return x, y, x + block["width"], y + block["height"]


def _arrange(words, head, free, rules, last_side) -> tuple[list[dict], str]:
    """A size and a place for every word: some above and some below, or all of them together."""
    options = []
    # Next to a big face there may be room for fewer words.
    for cut in _upper_words(words) if head else []:
        upper = _above(words[:cut], head, *rules, last_side, free)
        if upper:
            side, placed, bad = upper
            area = placed[0]["block"]
            free.taken = [area]
            cost, block, x, y = _below(words[cut:], head, *rules, free)
            free.taken = []
            lower = [{**word, "block": _box_of(block, x, y)} for word in _moved(block, x, y)]
            options.append((max(cost, bad), [*placed, *lower], side))
            break
    if not options or options[0][0] > TOO_BAD:
        cost, block, x, y = _below(words, head, *rules, free)
        together = [{**word, "block": _box_of(block, x, y)} for word in _moved(block, x, y)]
        options.append((cost + (0.1 if options else 0), together, last_side))
    if head and min(option[0] for option in options) > TOO_BAD:
        # The place under the face is taken, for example by a sign. Look everywhere.
        cost, block, x, y = _below(words, head, *rules, free, anywhere=True)
        together = [{**word, "block": _box_of(block, x, y)} for word in _moved(block, x, y)]
        options.append((cost + 0.1, together, last_side))
    _, placed, side = min(options, key=lambda option: option[0])
    return placed, side


def _below(
    words, head, small, big, widest, box, turn, free, anywhere=False
) -> tuple[float, dict, float, float]:
    """(cost, block, x, y) for the last words, under the face. Without a face, for all words."""
    if head:
        low = min((head["below"] or head["chin"]) + 0.02 * free.height, box[3])
    else:
        low = 0.56 * free.height
    # On a slide every empty place is good. Else people look for words in the lower half.
    top = low if head else box[1] if free.slide else 0.4 * free.height
    center = head["center"] if head else free.width / 2
    if anywhere:
        # Beside the head, on the side with more room.
        top = low = box[1]
        room = head["left"] - box[0], box[2] - head["right"]
        center = box[0] + room[0] / 2 if room[0] > room[1] else box[2] - room[1] / 2
    best = None
    for scale in (1.0, 0.85, 0.72, 0.62):
        block = _block(words, round(small * scale), round(big * scale), widest, turn)
        room = box[3] - low
        if block["height"] > room and scale > 0.62:
            continue
        spare = max(0.0, room - block["height"])
        # A face that fills the picture: the words may touch the chin, but stay readable.
        start = min(top, box[3] - block["height"])
        up = 0.7 if anywhere else 0.55 if head else 0.25
        wish = (
            min(max(center - block["width"] / 2, box[0]), box[2] - block["width"]),
            box[3] - block["height"] - spare * up,
        )
        cost, x, y = free.best(block, (box[0], start, box[2], box[3]), wish)
        cost += 2.5 * (1 - scale) * (0.4 if anywhere else 1)
        if best is None or cost < best[0]:
            best = (cost, block, x, y)
        if cost < 0.35:
            break
    return best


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


def ass_head(width: int, height: int, font: str) -> str:
    """The start of a caption file for FFmpeg. The words come after it."""
    return (
        f"[Script Info]\nScriptType: v4.00+\nPlayResX: {width}\nPlayResY: {height}\n"
        "WrapStyle: 2\nScaledBorderAndShadow: yes\n\n[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, BackColour, Bold,"
        " BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Words,{font},100,&H00FFFFFF,&H00000000,&H00000000,0,1,0,0,5,0,0,0,1\n"
        "\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV,"
        " Effect, Text\n"
    )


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
        if word["start"] >= start - 0.01 and not word.get("still"):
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
        ink = "&H1E1A17&" if word.get("dark") else "&HFFFFFF&"
        look += f"\\1c{ink}"
        if word.get("dark"):
            events.append(f"Dialogue: 1,{times}{{{look}}}{text}")
            continue
        shadow = (
            f"\\1a&H{clear:02X}&\\3a&H{clear:02X}&\\1c&H000000&\\bord{thick:.1f}\\blur{soft:.1f}"
        )
        events.append(f"Dialogue: 0,{times}{{{look}{shadow}}}{text}")
        events.append(f"Dialogue: 1,{times}{{{look}}}{text}")
    if not events:
        return False
    with open(path, "w", encoding="utf-8") as file:
        file.write(ass_head(width, height, FONT_NAME) + "\n".join(events) + "\n")
    return True


def font_folder(folder: str) -> str:
    """Copy the fonts next to the caption files. FFmpeg cannot open every Windows path."""
    for file in [*FONT_FILE.parent.glob("*.otf"), *FONT_FILE.parent.glob("*.ttf")]:
        target = Path(folder) / "fonts" / file.name
        # Two versions of a font can have the same size, so the time counts too.
        if not target.is_file() or not filecmp.cmp(file, target):
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, target)
    return f"{folder}/fonts"
