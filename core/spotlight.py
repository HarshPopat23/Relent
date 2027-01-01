"""The caption style "spotlight": one or two rows of words, and the word that is said has a color.

It uses the phrases, the map of free places and the camera changes of core/captions.py. All words of
a phrase are there from its start. Only the color moves, so the eye stays in one place.
"""

import math
from functools import lru_cache
from pathlib import Path

from core import captions

FONT_FILE = Path(__file__).with_name("fonts") / "InterDisplay-ExtraBold.otf"
FONT_NAME = "Inter Display ExtraBold"
TRACKING = -0.02
LINE_HEIGHT = 1.02
# Between two words, in letters heights. Enough for a word that grows, with its black edge.
SPACE = 0.27
# The color of the word that is said, and of the other words.
COLORS = {
    "yellow": ("#FFD60A", "#FFFFFF"),
    "green": ("#3DF07A", "#FFFFFF"),
    # White only stands out when the other words step back.
    "white": ("#FFFFFF", "#A9AFB6"),
    "red": ("#FF3B30", "#FFFFFF"),
}
BLACK = "#0B0D0F"
# The black edge, as a part of the size of the letters. It makes every color readable everywhere.
EDGE = 0.06
# The word that is said is a little bigger.
GROWS = 1.05

# For each kind of picture: size of the letters and the widest row (parts of the short side), the
# letters of a usual and of the longest phrase, and the height at which the words stand.
FORMS = {
    "tall": (0.098, 0.86, 17, 27, 0.69),
    "even": (0.088, 0.86, 18, 29, 0.8),
    "wide": (0.076, 1.15, 23, 36, 0.84),
}
MAX_WORDS = 7
# A phrase that is seen for a shorter time cannot be read.
SHORTEST_PHRASE = 0.5
# A word has its color for at least this long. Else it only blinks.
SHORTEST_LIGHT = 0.1
# The color goes this long after a word, when nobody speaks.
LIGHT_STAYS, QUIET = 0.2, 0.4


def phrases(words: list[dict], kind: str) -> list[dict]:
    """Short phrases that can be read at once. Every word knows when it has its color: on, off."""
    usual, longest = FORMS[kind][2:4]

    def cost_of(words: list[dict], first: int, last: int) -> float:
        part = words[first:last]
        letters = len(" ".join(word["text"] for word in part))
        if len(part) > 1 and letters > longest:
            return math.inf
        seconds = captions._stays(words, last) - part[0]["start"]
        cost = 0.016 * (letters - usual) ** 2 + (1.5 if len(part) == 1 else 0)
        cost += 7 * max(0, 0.8 - seconds) + 2 * max(0, seconds - 2.6)
        for word, after in zip(part, part[1:], strict=False):
            cost += 4 * word["stop"] + (4 if after["start"] - word["end"] > 0.6 else 0)
        return cost + captions.break_cost(words, first, last)

    found = _joined(captions.split(words, cost_of, MAX_WORDS), longest)
    for phrase in found:
        _lights(phrase)
    return found


def _joined(found: list[dict], longest: int) -> list[dict]:
    """Put a phrase that is gone at once together with the one before or after it: "right?"."""

    def fits(first: dict, second: dict) -> bool:
        if second["start"] - first["end"] > 0.05:
            return False
        words = [*first["words"], *second["words"]]
        return len(words) <= MAX_WORDS + 1 and len(" ".join(w["text"] for w in words)) <= longest

    done: list[dict] = []
    for phrase, after in zip(found, [*found[1:], None], strict=True):
        short = phrase["end"] - phrase["start"] < SHORTEST_PHRASE
        # A short one goes to the phrase before it. When that is full, it waits for the next one.
        waits = done and done[-1]["end"] - done[-1]["start"] < SHORTEST_PHRASE
        if (short or waits) and done and fits(done[-1], phrase):
            before = done[-1]["words"][-1]
            if before["stop"] == 2:
                # A new sentence starts here. Its first word belongs to the words after it.
                same = after and phrase["words"][-1]["stop"] < 2 and fits(phrase, after)
                if short and not waits and same:
                    done.append(phrase)
                    continue
                if before["text"][-1:].isalnum():
                    # Two sentences in one phrase: a dot shows where the first one ends.
                    before["text"] += "."
            words = [*done[-1]["words"], *phrase["words"]]
            done[-1] = {"words": words, "start": done[-1]["start"], "end": phrase["end"]}
            continue
        done.append(phrase)
    return done


def _lights(phrase: dict) -> None:
    """When each word has the color. One after the other, and never only for one picture."""
    words, start, end = phrase["words"], phrase["start"], phrase["end"]
    step = min(SHORTEST_LIGHT, (end - start) / (len(words) + 1))
    begins = [word["start"] for word in words]
    for number in range(1, len(begins)):
        begins[number] = max(begins[number], begins[number - 1] + step)
    # When that is too late for the last words, the words before them come a little earlier.
    latest = end - 1.5 * step
    for number in range(len(begins) - 1, 0, -1):
        begins[number] = min(begins[number], latest)
        latest = begins[number] - step
    for number, word in enumerate(words):
        after = begins[number + 1] if number + 1 < len(words) else end
        said = max(word["end"], begins[number] + step)
        word["on"] = begins[number]
        word["off"] = min(after, said + LIGHT_STAYS) if after - said > QUIET else after


@lru_cache(maxsize=64)
def _font(size: int):
    from PIL import ImageFont

    return ImageFont.truetype(str(FONT_FILE), size, layout_engine=ImageFont.Layout.BASIC)


@lru_cache(maxsize=4096)
def _width(text: str, size: int) -> float:
    font, gap = _font(size), round(TRACKING * size, 2)
    return sum(font.getlength(letter) + gap for letter in text) - gap


def _row_width(words: list[dict], size: int) -> float:
    return sum(_width(word["text"], size) for word in words) + SPACE * size * (len(words) - 1)


def _block(words: list[dict], size: int, widest: float) -> dict:
    """The words in one or two rows, each in the middle. It starts at 0, 0."""
    rows = [words]
    if len(words) > 1 and _row_width(words, size) > widest:

        def uneven(cut: int) -> float:
            first, second = (_row_width(part, size) for part in (words[:cut], words[cut:]))
            over = max(0, first - widest) + max(0, second - widest)
            # A row does not end with "the", just like a phrase.
            bad = max(0.0, captions.break_cost(words, 0, cut))
            return 10 * over + abs(first - second) + 0.5 * size * bad

        cut = min(range(1, len(words)), key=uneven)
        rows = [words[:cut], words[cut:]]
    size = min(size, *(int(size * widest / _row_width(row, size)) for row in rows))
    wides = [_row_width(row, size) for row in rows]
    total, placed = max(wides), []
    for number, (row, wide) in enumerate(zip(rows, wides, strict=True)):
        x = (total - wide) / 2
        for word in row:
            width = _width(word["text"], size)
            y = size * (0.76 + LINE_HEIGHT * number)
            placed.append({**word, "x": x, "y": y, "size": size, "width": width})
            x += width + SPACE * size
    return {
        "words": placed,
        "width": total,
        "height": size * (0.98 + LINE_HEIGHT * (len(rows) - 1)),
    }


def place(found: list[dict], seen: list[dict], width: int, height: int) -> list[dict]:
    """A size and a place for every word. All phrases stand at the same height, if it is free."""
    kind, short = captions.kind_of(width, height), min(width, height)
    size, widest, _, _, usual = FORMS[kind]
    side, top, bottom = captions.EDGES[kind]
    box = (side * width, top * height, (1 - side) * width, bottom * height)
    widest = min(widest * short, box[2] - box[0])
    changes = [one["new"] for one in seen if one.get("new") is not None]
    last, result = None, []
    for phrase in found:
        for shot in captions._shots(phrase, changes):
            block = _block(shot["words"], round(size * short), widest)
            now = captions._during(shot, seen)
            people = captions._head(shot, seen, width, height) is not None
            free = captions._Free(now, people, width, height)
            if any(abs(shot["start"] - at) < 0.05 for at in changes):
                # Another camera: the words may go back to their usual height.
                last = None
            x, last = _spot(block, free, box, usual * height, last)
            y = last - block["height"] / 2
            for word in block["words"]:
                here = {**word, "x": word["x"] + x, "y": word["y"] + y}
                here |= {"start": shot["start"], "until": shot["end"], "light": 0.0, "dark": False}
                here["still"] = shot["start"] > phrase["start"]
                result.append(here)
    return result


def _spot(block: dict, free, box: tuple, usual: float, last: float | None) -> tuple[float, float]:
    """(left edge, middle of the height) of the best place for this block.

    usual: the height where the words belong. last: where the phrase before this one stands.
    """
    left, top, right, bottom = box
    half, center = block["height"] / 2, (left + right - block["width"]) / 2
    spare = max(0.0, right - left - block["width"])
    low, high = top + half, max(top + half, bottom - half)
    heights = [low + (high - low) * step / 28 for step in range(29)]
    heights += [min(max(value, low), high) for value in (usual, last) if value is not None]
    best = None
    for middle in heights:
        for shift in (0, -0.25, 0.25, -0.5, 0.5) if spare > 0.1 * free.width else (0,):
            x = center + shift * spare
            area = x, middle - half, x + block["width"], middle + half
            y0, y1, x0, x1 = free.cells(area)
            face = free.share(free.faces, area) * (y1 - y0) * (x1 - x0)
            # Words with a black edge can be read on everything, so only faces and text matter.
            cost = 5 * min(1.0, face) + (0.4 if face > 0.05 else 0)
            cost += 4 * free.share(free.texts, area)
            cost += 2 * abs(middle - usual) / free.height + 1.5 * abs(shift) * spare / free.width
            if last is not None:
                # Words that jump up and down are hard to read.
                cost += 0.9 * abs(middle - last) / free.height
            if best is None or cost < best[0] - 1e-9:
                best = cost, x, middle
    return best[1], best[2]


def _bgr(color: str) -> str:
    return f"&H{color[5:7]}{color[3:5]}{color[1:3]}&"


def write(
    placed: list[dict],
    start: float,
    end: float,
    width: int,
    height: int,
    path: str,
    color: str = "yellow",
) -> bool:
    """Write the words that are seen from start to end as an ASS file. False when there are none."""
    line, ascent = captions._heights()
    bright, other = (_bgr(value) for value in COLORS[color])
    big, events = round(GROWS * 100), []
    for word in placed:
        if word["start"] >= end or word["until"] - start < 0.02:
            continue
        size, text = word["size"], word["text"]
        text = text.replace("\\", "/").replace("{", "(").replace("}", ")")
        gap = round(TRACKING * size, 2)
        x = word["x"] + (word["width"] + gap) / 2
        y = word["y"] + (line / 2 - ascent) * size
        look = f"\\an5\\pos({x:.1f},{y:.1f})\\fs{size * line:.1f}\\fsp{gap}"
        on = min(max(word["on"], word["start"]), word["until"])
        off = min(max(word["off"], on), word["until"])
        # Before, while, and after the word is said.
        parts = [(word["start"], on, 0), (on, off, 1), (off, word["until"], 2)]
        parts = [part for part in parts if part[1] - part[0] > 0.005]
        for number, (first, last, now) in enumerate(parts):
            begin, finish = max(0.0, first - start), min(end, last) - start
            if finish - begin < 0.005:
                continue
            new = first >= start - 0.01
            ink = bright if now == 1 else other
            move = ""
            if now == 1:
                move = f"\\t(0,90,\\fscx{big}\\fscy{big})" if new else f"\\fscx{big}\\fscy{big}"
            elif now == 2 and new and number:
                move = f"\\fscx{big}\\fscy{big}\\t(0,90,\\fscx100\\fscy100)"
            come = 70 if not number and new and not word.get("still") else 0
            go = 50 if number == len(parts) - 1 and last <= end + 0.01 else 0
            times = f"{captions._stamp(begin)},{captions._stamp(finish)},Words,,0,0,0,,"
            fade = f"\\fad({come},{go})" if come or go else ""
            edge = f"\\bord{EDGE * size:.1f}\\1c{ink}\\3c{_bgr(BLACK)}"
            soft = f"\\bord{0.1 * size:.1f}\\blur{0.07 * size:.1f}\\1a&HFF&\\3a&H70&\\3c&H000000&"
            # The word that is said stands over its neighbours.
            events.append(f"Dialogue: 0,{times}{{{look}{fade}{soft}{move}}}{text}")
            events.append(f"Dialogue: {1 + (now == 1)},{times}{{{look}{fade}{edge}{move}}}{text}")
    if not events:
        return False
    with open(path, "w", encoding="utf-8") as file:
        file.write(captions.ass_head(width, height, FONT_NAME) + "\n".join(events) + "\n")
    return True
