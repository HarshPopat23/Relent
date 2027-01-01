"""Zooms: where the picture goes closer to the speaker, how far, and how.

A zoom is saved in the timeline as a part of the source video: in, out, kind and size. moves() finds
out what it does in the finished edit: which point of the picture stays in its place, and how close
it can go so that the face stays inside. The finished video (filters) and the player of the app
(frontend/src/zoom.js) use the same moves, so they show the same.

plan() chooses the places of zooms by itself: words that matter and are said louder, whole
sentences, and the opening. It needs no AI model.
"""

import re
from fractions import Fraction

from core import vision
from core.captions import SMALL_WORDS, _plain, _weight

# The strengths that the user can choose, for each kind. "angle" has a near and a nearer one.
STRENGTHS = {
    "soft": {"punch": 1.12, "smooth": 1.12, "push": 1.08, "angle": (1.12, 1.22), "pull": 1.2},
    "normal": {"punch": 1.18, "smooth": 1.18, "push": 1.12, "angle": (1.18, 1.34), "pull": 1.3},
    "strong": {"punch": 1.28, "smooth": 1.28, "push": 1.2, "angle": (1.28, 1.5), "pull": 1.45},
}
# About one zoom in this many seconds, and the shortest time between two zooms.
OFTEN = {"few": (11.0, 4.0), "normal": (6.5, 1.8), "many": (4.0, 0.9)}
# Shortest and longest zoom of each kind, in seconds.
LENGTHS = {
    "punch": (0.8, 2.6),
    "smooth": (1.6, 4.2),
    "push": (3.2, 9.0),
    "angle": (2.0, 5.0),
    "pull": (2.6, 5.0),
}
# A smooth zoom needs this long to come and to go.
GLIDE = 0.4
# A smaller zoom than this looks like a mistake. Then there is no zoom.
SMALLEST = 1.04
# Parts shorter than this are only a flash.
SHORTEST_PART = 0.34
# When much more of the picture is text than usual in this edit, a title or a sheet came in. Nobody
# zooms there. A logo that is always there does not count.
MORE_TEXT, MUCH_TEXT = 0.09, 0.35
# Words that people say when something matters.
STRONG_WORDS = frozenset(
    "never always most best worst must important secret truth wrong biggest first only nothing "
    "everything nobody everyone impossible amazing crazy love hate free money stop remember "
    "problem reason mistake change dangerous incredible huge perfect terrible million billion "
    "why how power powerful fear dream win lose died dead kill life forever zero exactly".split()
)


def _runs(timeline: dict) -> list[tuple[int, int]]:
    """The parts of the source that are seen without a jump, in the order of the edit."""
    found: list[tuple[int, int]] = []
    for clip in timeline["clips"]:
        if found and found[-1][1] == clip["in"]:
            found[-1] = found[-1][0], clip["out"]
        else:
            found.append((clip["in"], clip["out"]))
    return found


def center_at(steps: list, inside: int) -> float:
    """Where the crop looks at this frame of a piece. A third number of a step is a slow move."""
    center = steps[0][1]
    for first, new, *glide in steps:
        if first > inside:
            break
        part = vision.glide_part((inside - first + 1) / glide[0]) if glide else 1
        center += (new - center) * part
    return center


def _cuts(looks: dict[int, dict], boxes) -> list[int]:
    """Frames of the source where the viewer sees another picture: a new camera, or a vertical video
    that goes to another person."""
    cameras = {look["cut"] for look in looks.values() if look.get("cut", -1) >= 0}
    return sorted(cameras | set(boxes.jumps))


def _looks_in(looks: dict[int, dict], first: int, last: int) -> list[tuple[int, dict]]:
    here = [(number, looks[number]) for number in sorted(looks) if first <= number < last]
    if here or not looks:
        return here
    near = min(looks, key=lambda number: abs(number - (first + last) / 2))
    return [(near, looks[near])]


def _base_box(timeline: dict, number: int, boxes) -> tuple:
    """The part of the source picture that is seen at this frame without a zoom."""
    for index, clip in enumerate(timeline["clips"]):
        if clip["in"] <= number < clip["out"]:
            return boxes(index, number - clip["in"])
    return boxes(0, 0)


def _people(look: dict, box: tuple) -> list[tuple]:
    """The faces that matter inside this box, as parts of the box, biggest first."""
    left, top, right, bottom = box
    wide, high = right - left, bottom - top
    faces = []
    for x0, y0, x1, y1 in look["faces"]:
        middle = (x0 + x1) / 2
        if not left <= middle <= right:
            continue
        faces.append(((x0 - left) / wide, (y0 - top) / high, (x1 - left) / wide, (y1 - top) / high))
    faces.sort(key=lambda face: -(face[3] - face[1]))
    return [face for face in faces if face[3] - face[1] >= 0.6 * (faces[0][3] - faces[0][1])]


def _fixed_point(low: float, high: float, wish: float, size: float) -> tuple[float, float]:
    """(size, point): zoom by size around this point, and low to high stays in the picture.

    A point p moves from p to fixed + (p - fixed) * size.
    """
    low, high = max(0.0, low), min(1.0, high)
    size = min(size, 1 / max(0.05, high - low))
    if size <= 1.001:
        return 1.0, wish
    least, most = (high * size - 1) / (size - 1), low * size / (size - 1)
    return size, min(1.0, max(0.0, min(most, max(least, wish))))


# A zoom may cover this much more of a caption word than the picture without the zoom does.
COVERED = 0.02


def _edit_seconds(timeline: dict, number: int) -> float:
    """The second of the finished edit in which this frame of the source is seen."""
    position = 0
    for clip in timeline["clips"]:
        if clip["in"] <= number < clip["out"]:
            return float((position + number - clip["in"]) / Fraction(timeline["rate"]))
        position += clip["out"] - clip["in"]
    return -1.0


def _hurts(words: list[dict], people: list[tuple], look: dict, box: tuple, zoomed: tuple) -> float:
    """How much of the words is hard to read in one picture. 0 is nothing.

    zoomed: (size, x, y). box: the part of the source that is seen. Faces with their hair, signs,
    and something dark behind dark letters are bad.
    """
    size, x, y = zoomed
    wide, high = box[2] - box[0], box[3] - box[1]
    worst = 0.0
    for word in words:
        left, top, right, bottom = word["box"]
        area, covered = max(1e-6, (right - left) * (bottom - top)), 0.0
        for x0, y0, x1, y1 in people:
            side, tall = 0.08 * (x1 - x0), y1 - y0
            face = x0 - side, y0 - 0.25 * tall, x1 + side, y1 + 0.03 * tall
            x0, x1 = (x + (value - x) * size for value in (face[0], face[2]))
            y0, y1 = (y + (value - y) * size for value in (face[1], face[3]))
            covered += max(0, min(right, x1) - max(left, x0)) * max(
                0, min(bottom, y1) - max(top, y0)
            )
        # The place of the source that is behind the word.
        across = [box[0] + wide * min(1, max(0, x + (v - x) / size)) for v in (left, right)]
        down = [box[1] + high * min(1, max(0, y + (v - y) / size)) for v in (top, bottom)]
        behind = across[0], down[0], across[1], down[1]
        # Hands and cups can look a little like letters, so only much text counts.
        text = float(vision._part_of_map(look["text"], *behind).mean()) / 255
        bad = covered / area + 0.1 * text
        if word.get("dark"):
            light = float(vision._part_of_map(look["light"], *behind).mean())
            bad += max(0.0, 150 - light) / 150
        worst = max(worst, bad)
    return worst


def _focus(seen: list[tuple], size: float) -> tuple[float, float, float]:
    """(size, x, y) for a part of the video. Hair and chin stay inside, and captions stay readable.

    seen: (people, caption words, look, box of the source) for each picture. The words never move.
    When the zoom would push a face under them, it zooms around another point, or less.
    """
    faces = [people for people, *_ in seen if people]
    every = [face for people in faces for face in people]
    if every:
        sides = [(x1 - x0, y1 - y0) for x0, y0, x1, y1 in every]
        left = min(f[0] - 0.18 * s[0] for f, s in zip(every, sides, strict=True))
        right = max(f[2] + 0.18 * s[0] for f, s in zip(every, sides, strict=True))
        top = min(f[1] - 0.38 * s[1] for f, s in zip(every, sides, strict=True))
        bottom = max(f[3] + 0.18 * s[1] for f, s in zip(every, sides, strict=True))

        def middle(first, last) -> float:
            values = sorted((first(people) + last(people)) / 2 for people in faces)
            return values[len(values) // 2]

        x0, x1 = min(f[0] for f in every), max(f[2] for f in every)
        y0, y1 = min(f[1] for f in every), max(f[3] for f in every)
        x = middle(lambda p: min(f[0] for f in p), lambda p: max(f[2] for f in p))
        y = middle(lambda p: min(f[1] for f in p), lambda p: max(f[3] for f in p))
        # Around the chin, a face does not come nearer to the words below it. And so on.
        points = [
            (x, y),
            (x, y1),
            (x, y0),
            (x0, y),
            (x1, y),
            (x0, y1),
            (x1, y1),
            (x0, y0),
            (x1, y0),
        ]
        size = min(_fixed_point(left, right, x, size)[0], _fixed_point(top, bottom, y, size)[0])
    else:
        points, left, right, top, bottom = [(0.5, 0.45)], 0.5, 0.5, 0.45, 0.45
    with_words = [one for one in seen if one[1]]
    before = [
        _hurts(words, people, look, box, (1.0, 0.5, 0.5)) for people, words, look, box in with_words
    ]
    while size >= SMALLEST:
        for wish_x, wish_y in points:
            x, y = (
                _fixed_point(left, right, wish_x, size)[1],
                _fixed_point(top, bottom, wish_y, size)[1],
            )
            if all(
                _hurts(words, people, look, box, (size, x, y)) <= old + COVERED
                for (people, words, look, box), old in zip(with_words, before, strict=True)
            ):
                return size, x, y
        size -= 0.02
    return 1.0, 0.5, 0.5


def moves(timeline: dict, looks: dict[int, dict], boxes, captions: list[dict] = ()) -> list[dict]:
    """What every zoom does in the edit, in frames of the source video.

    boxes(piece, frame in the piece): the part of the picture that is seen without a zoom.
    boxes.jumps: frames of the source where that part jumps to another place.
    captions: the words of the finished edit: start, until, box (parts of the picture) and dark.
    They are fixed. A zoom that would make one of them hard to read gets another point or is smaller.
    Each move: in, out, size, x and y (the point that stays, as a part of the picture that is
    seen), curve, and for the curve "hold" the frames to come and to go (rise, fall), or for the
    others the part of the way at the start and at the end (begin, finish).
    """
    rate, found = Fraction(timeline["rate"]), []
    shortest, glide = round(SHORTEST_PART * rate), round(GLIDE * rate)
    cuts = _cuts(looks, boxes)
    for zoom in timeline.get("zooms", []):
        # A new camera ends the zoom. When the zoom started just before it, the new camera has it.
        edges = [zoom["in"], *(cut for cut in cuts if zoom["in"] < cut < zoom["out"]), zoom["out"]]
        start, end = max(zip(edges, edges[1:], strict=False), key=lambda part: part[1] - part[0])
        parts = []
        for first, last in _runs(timeline):
            part = max(start, first), min(end, last)
            if part[1] - part[0] >= min(shortest, end - start):
                parts.append(part)
        whole = sum(last - first for first, last in parts)
        done = 0
        for number, (first, last) in enumerate(parts):
            seen = []
            for frame, look in _looks_in(looks, first, last):
                box, at = _base_box(timeline, frame, boxes), _edit_seconds(timeline, frame)
                # A word between two pictures counts for both.
                words = [w for w in captions if w["start"] - 0.2 < at < w["until"] + 0.2]
                seen.append((_people(look, box), words, look, box))
            size, x, y = _focus(seen, zoom["size"])
            length = last - first
            begin, done = done / whole, done + length
            if size < SMALLEST:
                continue
            move = {"zoom": zoom["id"], "in": first, "out": last, "size": round(size, 4)}
            move |= {"x": round(x, 4), "y": round(y, 4)}
            if zoom["kind"] in ("push", "pull"):
                move |= {"curve": zoom["kind"], "begin": round(begin, 4)}
                move["finish"] = round(done / whole, 4)
            else:
                slow = min(glide, round(0.3 * length)) if zoom["kind"] == "smooth" else 0
                # At a cut nothing glides: the new picture is another one anyway.
                move |= {"curve": "hold", "rise": slow if number == 0 else 0}
                move["fall"] = slow if number == len(parts) - 1 and last == zoom["out"] else 0
            found.append(move)
    return sorted(found, key=lambda move: move["in"])


def part_at(move: dict, number: int) -> float:
    """How much of the zoom is there at this frame of the source: 0 is nothing, 1 is all."""
    first, last = move["in"], move["out"]
    if not first <= number < last:
        return 0.0
    if move["curve"] == "hold":
        rise = (number - first + 1) / move["rise"] if move["rise"] else 1
        fall = (last - number) / move["fall"] if move["fall"] else 1
        return vision.glide_part(min(rise, fall))
    way = (number - first) / max(1, last - first - 1)
    way = move["begin"] + (move["finish"] - move["begin"]) * way
    return way if move["curve"] == "push" else 1 - vision.glide_part(way)


def box_at(found: list[dict], number: int) -> tuple | None:
    """Left, top, right, bottom of what is seen, as parts of the picture without a zoom."""
    for move in found:
        if move["in"] <= number < move["out"]:
            away = (1 - 1 / move["size"]) * part_at(move, number)
            left, top = move["x"] * away, move["y"] * away
            return left, top, left + 1 - away, top + 1 - away
    return None


def filters(found: list[dict], first: int, last: int) -> str:
    """FFmpeg filters for a piece of the source, from frame first to last. Empty without a zoom.

    The usual zoom filter of FFmpeg moves the picture in whole pixels, which shakes. "perspective"
    does not. It counts its pictures from 1.
    """
    chain = ""
    for move in found:
        start, end = max(first, move["in"]), min(last, move["out"])
        if start >= end:
            continue
        away = 1 - 1 / move["size"]
        # n is 0 at the first frame of the move.
        n = f"(in{first - move['in'] - 1:+d})"
        length = move["out"] - move["in"]
        if move["curve"] == "hold":
            ways = []
            if move["rise"]:
                ways.append(f"({n}+1)/{move['rise']}")
            if move["fall"]:
                ways.append(f"({length}-{n})/{move['fall']}")
            way = f"min({','.join(ways)})" if len(ways) == 2 else "".join(ways)
            part = f"(0.5-0.5*cos(PI*min(1,{way})))" if ways else ""
        else:
            step = (move["finish"] - move["begin"]) / max(1, length - 1)
            way = f"({move['begin']}+{step:.8f}*{n})"
            part = way if move["curve"] == "push" else f"(0.5+0.5*cos(PI*{way}))"

        def edge(side: str, at: int, share: float, part=part, away=away) -> str:
            value = f"{share * away:.6f}" + (f"*{part}" if part else "")
            return f"'{side}*(1-{value})'" if at else f"'{side}*{value}'"

        x, y = move["x"], move["y"]
        left, right = edge("W", 0, x), edge("W", 1, 1 - x)
        top, bottom = edge("H", 0, y), edge("H", 1, 1 - y)
        chain += (
            f",perspective=x0={left}:y0={top}:x1={right}:y1={top}:x2={left}:y2={bottom}"
            f":x3={right}:y3={bottom}:interpolation=cubic:eval={'frame' if part else 'init'}"
            f":enable='between(n,{start - first},{end - first - 1})'"
        )
    return chain


# The choice of places.


def _loudness(sound, words: list[dict]) -> None:
    """Give every word "loud": how much louder it is than the words around it, about -2 to 3."""
    import numpy

    levels = []
    for word in words:
        part = sound[int(word["start"] * 16000) : int(word["end"] * 16000)].astype(float)
        levels.append(20 * numpy.log10(1 + numpy.sqrt((part**2).mean())) if len(part) else 0.0)
    levels = numpy.array(levels)
    for number, word in enumerate(words):
        near = levels[max(0, number - 20) : number + 21]
        spread = max(2.5, float(numpy.percentile(near, 75) - numpy.percentile(near, 25)))
        word["loud"] = float(max(-2, min(3, (levels[number] - numpy.median(near)) / spread)))


def heard_words(timeline: dict, lines: list[dict]) -> list[dict]:
    """The words of the edit with their seconds in the source video, one list for all runs.

    "run": the number of the part without a jump. "ends": a sentence ends here.
    """
    from core.timeline import _words_of, word_moment

    rate, found = Fraction(timeline["rate"]), []
    every = [word for line in lines for word in _words_of(line)]
    for run, (first, last) in enumerate(_runs(timeline)):
        here: list[dict] = []
        for start, end, text in every:
            if not first <= word_moment(start, end) * rate < last or not text.strip():
                continue
            # The times of two lines can overlap. The order of the words is right.
            start = max(float(start), here[-1]["start"] if here else 0.0)
            end = max(start + 0.05, float(end))
            here.append({"start": start, "end": end, "text": text.strip(), "run": run})
        for word, after in zip(here, [*here[1:], None], strict=False):
            stop = bool(re.search(r"[.?!][\"”’)]*$", word["text"]))
            gap = after["start"] - word["end"] if after else 9.0
            word["ends"] = stop or gap > 0.6
            word["rests"] = word["ends"] or gap > 0.3 or word["text"].endswith((",", ";", ":"))
        found += here
    return found


def _stages(timeline: dict, looks: dict[int, dict], boxes) -> list[dict]:
    """Parts without a cut, in frames of the source, with what is good or bad for a zoom there.

    "new": it starts with another camera, not only with a jump in the same picture.
    """
    found = []
    cuts = _cuts(looks, boxes)
    usual = []
    for number, (first, last) in enumerate(_runs(timeline)):
        edges = [first, *(cut for cut in cuts if first < cut < last), last]
        for start, end in zip(edges, edges[1:], strict=False):
            here = []
            for frame, look in _looks_in(looks, start, end):
                box = _base_box(timeline, frame, boxes)
                text = float(vision._part_of_map(look["text"], *box).mean()) / 255
                face = bool(_people(look, box))
                here.append((frame, face, text))
                if face:
                    usual.append(text)
            new = start in cuts or number == 0
            found.append({"in": start, "out": end, "looks": here, "new": new})
    limit = min(MUCH_TEXT, (sorted(usual)[len(usual) // 2] if usual else 0) + MORE_TEXT)
    for stage in found:
        stage["good"] = [(frame, face and text < limit) for frame, face, text in stage["looks"]]
    return found


def _is_good(stage: dict, start: int, end: int) -> bool:
    """True when this part of a stage shows a face all the time, and no sheet or title."""
    every = [good for number, good in stage["good"] if start <= number < end]
    return bool(every) and sum(every) >= 0.8 * len(every)


def _sentences(words: list[dict]) -> list[tuple[int, int]]:
    """(first, last) number of the words of each sentence, in one run."""
    found, first = [], 0
    for number, word in enumerate(words):
        if word["ends"] or number + 1 == len(words) or words[number + 1]["run"] != word["run"]:
            found.append((first, number))
            first = number + 1
    return found


class _Places:
    """The zooms that are chosen so far. It knows the rules for a new one."""

    def __init__(self, timeline, words, stages, strength: str, gap: float):
        self.timeline, self.words, self.stages = timeline, words, stages
        self.sizes, self.gap = STRENGTHS[strength], gap
        self.rate = Fraction(timeline["rate"])
        self.chosen: list[dict] = []

    def add(self, kind: str, start: float, ends: list[float], size=None, gap=None) -> bool:
        """Add a zoom from this second to the best of these ends. False when there is no room."""
        gap = self.gap if gap is None else gap
        least, most = LENGTHS[kind]
        first = round(start * self.rate)
        stage = next((s for s in self.stages if s["in"] <= first < s["out"]), None)
        if stage is None:
            return False
        if first - stage["in"] < 0.5 * self.rate:
            # So soon after a cut, two changes would follow each other.
            if kind in ("punch", "smooth", "angle") and stage["new"]:
                return False
            # A slow move can start with the cut. And a zoom hides a jump in the same picture.
            first = stage["in"]
        last = stage["out"]
        after = [zoom["in"] for zoom in self.chosen if zoom["in"] >= first]
        room = min([last, *(zoom - round(gap * self.rate) for zoom in after)])
        before = [zoom["out"] for zoom in self.chosen if zoom["in"] < first]
        if before and max(before) + round(gap * self.rate) > first:
            return False
        good = [
            e for e in (round(end * self.rate) for end in ends) if least * self.rate <= e - first
        ]
        end = min(
            [*(e for e in good if e - first <= most * self.rate), first + round(most * self.rate)]
        )
        if kind in ("push", "angle", "pull"):
            # These belong to whole sentences: take the longest that fits.
            fits = [e for e in good if e - first <= most * self.rate]
            end = max(fits) if fits else first + round(most * self.rate)
        # A moment before a cut, the cut itself is the better end.
        end = last if last - end < 0.5 * self.rate else end
        end = min(end, room)
        if end - first < least * self.rate or not _is_good(stage, first, end):
            return False
        size = size or self.sizes[kind]
        size = size[0] if isinstance(size, tuple) else size
        self.chosen.append({"in": first, "out": end, "kind": kind, "size": size})
        return True


def _ends_after(words: list[dict], number: int) -> list[float]:
    """Seconds where a zoom that starts at this word can end: after a sentence, or at a rest."""
    found = []
    for word, after in zip(words[number:], [*words[number + 1 :], None], strict=True):
        if word["run"] != words[number]["run"] or word["start"] - words[number]["start"] > 10:
            break
        if word["rests"]:
            late = word["end"] + 0.15
            follows = after is not None and after["run"] == word["run"]
            found.append(max(word["end"], min(late, after["start"] - 0.05)) if follows else late)
    return found


def _scores(words: list[dict]) -> list[float]:
    found = []
    for number, word in enumerate(words):
        plain = _plain(word["text"])
        score = 0.5 * _weight(word, word["ends"]) + 1.3 * word.get("loud", 0)
        score += 2 if plain in STRONG_WORDS else 0
        before = words[number - 1] if number else None
        if before and before["run"] == word["run"] and word["start"] - before["end"] > 0.35:
            # A short rest before a word is how people make it big.
            score += 1
        found.append(score - (4 if plain in SMALL_WORDS else 0))
    return found


def plan(
    timeline: dict,
    lines: list[dict],
    looks: dict[int, dict],
    boxes,
    sound=None,
    kind: str = "auto",
    strength: str = "normal",
    often: str = "normal",
) -> list[dict]:
    """Zooms for the whole edit: in, out, kind and size. Empty when no place is good."""
    words = heard_words(timeline, lines)
    if not words:
        return []
    if sound is not None and len(sound):
        _loudness(sound, words)
    every, gap = OFTEN[often]
    stages = _stages(timeline, looks, boxes)
    places = _Places(timeline, words, stages, strength, gap)
    rate = places.rate
    seconds = float(sum(s["out"] - s["in"] for s in stages) / rate)
    wanted = max(1, round(seconds / every))
    sentences = _sentences(words)
    if kind in ("auto", "pull"):
        _opening(places, words)
    if kind in ("auto", "push"):
        _calm(places, words, sentences, 1 + int(seconds / (every * (5 if kind == "auto" else 1))))
    if kind == "angle" or (kind == "auto" and _one_camera(stages, rate)):
        _angles(places, words, every, wanted if kind == "angle" else 1 + wanted // 4)
    if kind == "pull":
        for first, _ in sentences:
            if len(places.chosen) < wanted:
                places.add("pull", words[first]["start"] - 0.05, _ends_after(words, first))
    if kind in ("auto", "punch", "smooth"):
        _key_words(places, words, kind, wanted)
    return sorted(places.chosen, key=lambda zoom: zoom["in"])


def _opening(places: _Places, words: list[dict]) -> None:
    """Start close and open up, when the edit starts with a face."""
    first = places.timeline["clips"][0]["in"]
    places.add("pull", float(first / places.rate), _ends_after(words, 0))


def _one_camera(stages: list[dict], rate: Fraction) -> bool:
    """True when most of the edit is long shots, so the picture never changes by itself."""
    whole = sum(stage["out"] - stage["in"] for stage in stages)
    long = sum(s["out"] - s["in"] for s in stages if s["out"] - s["in"] > 12 * rate)
    return long * 2 > whole


def _calm(places: _Places, words: list[dict], sentences: list, most: int) -> None:
    """A slow push belongs to a long sentence that is said calmly."""

    def excited(part: tuple[int, int]) -> float:
        here = words[part[0] : part[1] + 1]
        return sum(word.get("loud", 0) for word in here) / len(here) - 0.04 * len(here)

    long = [
        part
        for part in sentences
        if words[part[1]]["end"] - words[part[0]]["start"] >= LENGTHS["push"][0] + 0.3
    ]
    added = 0
    for first, _ in sorted(long, key=excited):
        if added >= most:
            return
        added += places.add("push", words[first]["start"] - 0.05, _ends_after(words, first))


def _angles(places: _Places, words: list[dict], every: float, most: int) -> None:
    """Near, normal, nearer: another distance starts with a sentence, or after a short rest."""
    last, added = -99.0, 0
    near = places.sizes["angle"]
    for first, word in enumerate(words):
        if first and words[first - 1]["run"] == word["run"] and not words[first - 1]["rests"]:
            continue
        start = word["start"] - 0.05
        if added >= most:
            return
        if start - last < min(every, 4.5) * 0.6 and start >= last:
            continue
        ends = _ends_after(words, first)
        if places.add("angle", start, ends, near[added % 2], min(places.gap, 1.2)):
            last, added = places.chosen[-1]["out"] / places.rate, added + 1


def _key_words(places: _Places, words: list[dict], kind: str, wanted: int) -> None:
    """The words that matter most: a punch for a loud one, else a smooth zoom."""
    scores = _scores(words)
    # With many zooms, also words that matter less get one.
    least = 0 if places.gap < 1 else 2
    for number in sorted(range(len(words)), key=lambda number: -scores[number]):
        if len(places.chosen) >= wanted:
            return
        if scores[number] < least:
            return
        word = words[number]
        which = kind
        if kind == "auto":
            which = "punch" if word.get("loud", 0) > 1 else "smooth"
            near = sorted(places.chosen, key=lambda z: abs(z["in"] / places.rate - word["start"]))[
                :2
            ]
            if len(near) == 2 and all(zoom["kind"] == which for zoom in near):
                # Three times the same is boring.
                which = "smooth" if which == "punch" else "punch"
        # A smooth zoom arrives with the word. A punch is there when the word starts.
        start = word["start"] - (0.3 if which == "smooth" else 0.04)
        places.add(which, max(0.0, start), _ends_after(words, number))
