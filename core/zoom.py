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
    "soft": {"punch": 1.15, "smooth": 1.15, "push": 1.1, "angle": (1.15, 1.28), "pull": 1.2},
    "normal": {"punch": 1.25, "smooth": 1.25, "push": 1.18, "angle": (1.25, 1.42), "pull": 1.3},
    "strong": {"punch": 1.38, "smooth": 1.38, "push": 1.28, "angle": (1.38, 1.6), "pull": 1.45},
}
# About one zoom in this many seconds, and the shortest time between two zooms.
OFTEN = {"few": (11.0, 4.0), "normal": (6.5, 1.8), "many": (4.0, 0.5)}
# Shortest and longest zoom of each kind, in seconds.
LENGTHS = {
    "punch": (0.8, 2.6),
    "smooth": (1.8, 4.2),
    "push": (2.2, 9.0),
    "angle": (1.5, 5.0),
    "pull": (2.6, 5.0),
}
# A zoom that stays is best about this long.
BEST_LENGTH = {"punch": 1.6, "smooth": 3.0}
# A sentence of this many seconds is long enough for a slow push.
CALM_LENGTH = 3.5
# A smooth zoom needs this long to come, a punch this long, and every zoom this long to go.
GLIDE, SNAP, BACK = 0.6, 0.28, 0.5
# While a zoom stays, it still comes this part of the way closer. A picture that stands completely
# still after a move looks like a machine.
CREEP = 0.1
# Where the middle of the face goes in a zoom, as parts of the picture.
FACE_X, FACE_Y = 0.5, 0.38
# In a picture of several people, the face of the speaker becomes this high. Never closer than this.
SPEAKER_FACE, CLOSEST = {"soft": 0.3, "normal": 0.36, "strong": 0.42}, 1.8
# A smaller zoom than this looks like a mistake. Then there is no zoom.
SMALLEST = 1.04
# Parts shorter than this are only a flash.
SHORTEST_PART = 0.34
# When much more of the picture is text than usual in this edit, a title or a sheet came in. Nobody
# zooms there. A logo that is always there does not count.
MORE_TEXT, MUCH_TEXT = 0.09, 0.35
# A new part of a long sentence starts with one of these. So a zoom can end before them.
NEW_PART = frozenset("and but because when while where who which so or if then although".split())
# A zoom looks at the pictures this many seconds before and after it, to know what a title is.
AROUND = 8
# A person far away on a stage gets a bigger zoom: this many times more than usual.
FAR_MORE, FAR_MOST = 1.7, 1.5
# A face lower than this part of the picture belongs to somebody far away.
FAR_FACE = 0.085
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
    return sorted(_cameras(looks) | set(boxes.jumps))


def _cameras(looks: dict[int, dict]) -> set[int]:
    return {cut for look in looks.values() if (cut := look.get("camera", look.get("cut", -1))) >= 0}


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


def _around(timeline: dict, looks: dict[int, dict], first: int, last: int) -> list[int]:
    """Frames with a picture, from a few seconds before this part to a few seconds after it."""
    wide = round(AROUND * Fraction(timeline["rate"]))
    parts = [
        (max(clip["in"], first - wide), min(clip["out"], last + wide)) for clip in timeline["clips"]
    ]
    return [n for n in sorted(looks) if any(start <= n < end for start, end in parts)]


def _far_person(
    looks: dict[int, dict], cameras: set[int], near: list[int], first: int, last: int
) -> dict[int, tuple]:
    """The small face of the one person in a shot from far away, for each picture of this part.

    Empty when there is a normal face in the shot, or a crowd. Someone who turns away for a moment
    is still there, so pictures between count too.
    """
    start = max((cut for cut in cameras if cut <= first), default=-1)
    end = min((cut for cut in cameras if cut >= last), default=last + 10**9)
    shot = [number for number in near if start <= number < end]
    small, near_faces = {}, 0
    for number in shot:
        faces = [*looks[number]["faces"], *looks[number].get("far", [])]
        near_faces += any(face[3] - face[1] > FAR_FACE for face in faces)
        if faces:
            small[number] = faces
    if near_faces * 10 > len(shot):
        return {}
    if len(small) < 2 or len(small) * 4 < len(shot):
        return {}
    if sorted(len(faces) for faces in small.values())[len(small) // 2] > 2:
        return {}
    path: dict[int, tuple] = {}
    for number, faces in small.items():
        if path:
            before = path[max(path)]
            faces = [face for face in faces if abs(face[0] - before[0]) < 0.12]
        if faces:
            path[number] = max(faces, key=lambda face: face[3] - face[1])
    if len(path) < 2 or len(path) * 4 < len(shot):
        return {}
    return {
        number: path[min(path, key=lambda other: abs(other - number))]
        for number in shot
        if first <= number < last
    }


def _same_line(one: tuple, other: tuple) -> bool:
    return (
        abs(one[0] - other[0]) < 0.012
        and abs(one[1] - other[1]) < 0.012
        and abs(one[3] - other[3]) < 0.014
        and abs(one[2] - other[2]) < 0.05
    )


def _titles(
    looks: dict[int, dict], cameras: set[int], near: list[int]
) -> list[tuple[int, int, tuple]]:
    """Names, captions and other text that comes or goes: (first frame, last frame, its box).

    A title stands completely still, and it comes or goes while the camera is the same, or it stays
    when the camera changes. Then the place of it is much emptier without it. Cups, microphones and
    signs in the room can look like letters too, but they are there all the time.
    """
    tracks: list[list[tuple[int, tuple]]] = []
    for index, number in enumerate(near):
        for line in looks[number].get("lines", []):
            for track in tracks:
                if 0 < index - track[-1][0] <= 2 and _same_line(track[-1][1], line):
                    track.append((index, line))
                    break
            else:
                tracks.append([(index, line)])
    found = []
    for track in tracks:
        if len(track) < 4:
            continue
        start, end = track[0][0], track[-1][0]
        boxes = sorted(line for _, line in track)
        box = boxes[len(boxes) // 2]
        if box[3] > 0.97:
            # A title is never cut by the edge of the picture. This is something on a table.
            continue
        again = sum(
            any(_same_line(box, line) for line in looks[number].get("lines", []))
            for index, number in enumerate(near)
            if index < start - 1 or index > end + 1
        )
        if again > 1:
            # It was there before, and somebody only stood in front of it: a sign or a cup.
            continue
        shots = [0, *(i for i, n in enumerate(near) if i and _between(cameras, near[i - 1], n))]
        here = [i for i in shots if start < i <= end]
        first = max(i for i in shots if i <= start)
        last = min((i for i in shots if i > end), default=len(near))
        busy = [
            float(vision._part_of_map(looks[number]["busy"], *box).mean())
            for number in near[first:last]
        ]
        # Right next to it, a title can still be half there.
        out = [b for i, b in enumerate(busy, first) if i < start - 1 or i > end + 1]
        inside = sorted(busy[i - first] for i, _ in track)
        comes = len(out) >= 2 and inside[len(inside) // 2] - sorted(out)[1] >= 22
        # A logo that is always there is no title.
        stays = bool(here) and len(track) < 0.7 * len(near) and not out
        if comes or stays:
            found.append((near[max(0, start - 2)], near[min(len(near) - 1, end + 2)], box))
    return found


def _between(cameras: set[int], before: int, number: int) -> bool:
    return any(before < cut <= number for cut in cameras)


def _inside(box: tuple, seen: tuple) -> tuple | None:
    """A title as a part of what is seen, with some air. None when it is not seen.

    When a vertical crop cuts it on the sides anyway, only its height counts.
    """
    left, top, right, bottom = seen
    wide, high, air = right - left, bottom - top, 0.5 * (box[3] - box[1])
    shown = min(box[2], right) - max(box[0], left)
    if shown < 0.3 * (box[2] - box[0]):
        return None
    y0, y1 = max(0.0, (box[1] - air - top) / high), min(1.0, (box[3] + air - top) / high)
    if shown < 0.98 * (box[2] - box[0]):
        return 0.5, y0, 0.5, y1
    return (
        max(0.0, (box[0] - air - left) / wide),
        y0,
        min(1.0, (box[2] + air - left) / wide),
        y1,
    )


def _seen_in(
    timeline: dict, looks: dict, cameras: set[int], boxes, captions, first, last, who=None
) -> list[dict]:
    """What the viewer sees in each picture of a part without a cut.

    people: the faces that stay in the picture. others: faces that may leave it, when the zoom is
    for one person. who: the place of this person from left to right, as a part of the source.
    keep: what must stay in the picture too, such as a title. words: captions.
    """
    near = _around(timeline, looks, first, last)
    titles, far = _titles(looks, cameras, near), _far_person(looks, cameras, near, first, last)
    seen = []
    for frame, look in _looks_in(looks, first, last):
        box, at = _base_box(timeline, frame, boxes), _edit_seconds(timeline, frame)
        people, keep = _people(look, box), []
        for start, end, title in titles:
            if start <= frame <= end and (place := _inside(title, box)):
                keep.append(place)
        small = _people({"faces": [far[frame]]}, box) if frame in far else []
        for x0, y0, x1, y1 in small:
            wide, high = x1 - x0, y1 - y0
            keep.append((x0 - 1.2 * wide, y0 - 0.4 * high, x1 + 1.2 * wide, y1 + 3 * high))
        # A word between two pictures counts for both.
        words = [w for w in captions if w["start"] - 0.2 < at < w["until"] + 0.2]
        others = []
        if who is not None and not small and len(people) > 1:
            place = (who - box[0]) / (box[2] - box[0])
            people = sorted(people, key=lambda face: abs((face[0] + face[2]) / 2 - place))
            people, others = people[:1], people[1:]
        seen.append(
            {"frame": frame, "people": small or people, "far": bool(small), "keep": keep}
            | {"others": others}
            | {"words": words, "look": look, "box": box}
        )
    return seen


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


def _share_seen(face: tuple, size: float, x: float) -> float:
    """How much of a face is still in the picture from left to right, from 0 to 1."""
    left, right = (x + (value - x) * size for value in (face[0], face[2]))
    return max(0.0, min(1.0, right) - max(0.0, left)) / max(1e-6, right - left)


def _focus(seen: list[dict], size: float) -> tuple[float, float, float]:
    """(size, x, y) for a part of the video. Hair and chin stay inside, and captions stay readable.

    seen: see _seen_in. The picture goes to the face, like a camera does, not only closer. The words
    never move. When the zoom would push a face under them, it zooms around another point, or less.
    """
    faces = [one["people"] for one in seen if one["people"]]
    every = [face for people in faces for face in people]
    keep = [box for one in seen for box in one["keep"]]
    with_words = [one for one in seen if one["words"]]
    others = [one["others"] for one in seen if one.get("others")]
    if every:
        sides = [(x1 - x0, y1 - y0) for x0, y0, x1, y1 in every]
        left = min(f[0] - 0.18 * s[0] for f, s in zip(every, sides, strict=True))
        right = max(f[2] + 0.18 * s[0] for f, s in zip(every, sides, strict=True))
        # With a title below, a little less air above the hair leaves room for the zoom.
        hair = 0.26 if keep else 0.38
        top = min(f[1] - hair * s[1] for f, s in zip(every, sides, strict=True))
        bottom = max(f[3] + 0.18 * s[1] for f, s in zip(every, sides, strict=True))

        def middle(first, last) -> float:
            values = sorted((first(people) + last(people)) / 2 for people in faces)
            return values[len(values) // 2]

        x0, x1 = min(f[0] for f in every), max(f[2] for f in every)
        y0, y1 = min(f[1] for f in every), max(f[3] for f in every)
        x = middle(lambda p: min(f[0] for f in p), lambda p: max(f[2] for f in p))
        y = middle(lambda p: min(f[1] for f in p), lambda p: max(f[3] for f in p))
    else:
        x, y = 0.5, 0.45
        left, right, top, bottom = x, x, y, y
    if keep:
        left, right = min(left, *(k[0] for k in keep)), max(right, *(k[2] for k in keep))
        top, bottom = min(top, *(k[1] for k in keep)), max(bottom, *(k[3] for k in keep))

    def points(size: float) -> list[tuple]:
        if not every:
            return [(x, y)]
        # The point to zoom around, so that the face arrives in the middle.
        to_x, to_y = (x * size - FACE_X) / (size - 1), (y * size - FACE_Y) / (size - 1)
        found = [(to_x, to_y), (x, to_y), (to_x, y)]
        if others:
            # A little to the side, so that the other person is not cut in two.
            found += [(-99, to_y), (99, to_y)]
        # Around the chin, a face does not come nearer to the words below it. And so on.
        found += [(x, y), (x, y1), (x, y0), (x0, y), (x1, y)]
        return found + [(x0, y1), (x1, y1), (x0, y0), (x1, y0)]

    def hurts(one: dict, zoomed: tuple) -> float:
        people = [*one["people"], *one.get("others", [])]
        return _hurts(one["words"], people, one["look"], one["box"], zoomed)

    before = [hurts(one, (1.0, 0.5, 0.5)) for one in with_words]

    def good(size: float, whole: bool) -> tuple[float, float] | None:
        for wish in points(size):
            x = _fixed_point(left, right, wish[0], size)[1]
            y = _fixed_point(top, bottom, wish[1], size)[1]
            shares = [_share_seen(face, size, x) for faces in others for face in faces]
            cut = sum(0.1 < share < 0.95 for share in shares)
            if whole and cut * 8 > len(shares):
                continue
            if all(
                hurts(one, (size, x, y)) <= old + COVERED
                for one, old in zip(with_words, before, strict=True)
            ):
                return x, y
        return None

    def possible(size: float) -> float:
        return min(_fixed_point(left, right, x, size)[0], _fixed_point(top, bottom, y, size)[0])

    if others:
        # A little closer is better than half of another face at the edge.
        for closer in range(9):
            asked = min(CLOSEST, size + 0.05 * closer)
            if possible(asked) >= asked - 0.001 and (place := good(asked, True)):
                return asked, *place
    size = possible(size)
    while size >= SMALLEST:
        if place := good(size, False):
            return size, *place
        size -= 0.02
    return 1.0, 0.5, 0.5


def _without_end(seen: list[dict], size: float, least: int) -> tuple[tuple, int | None]:
    """(focus, frame where the zoom has to end, or None) for a smooth zoom.

    When somebody bows or walks away at the end, that one moment would make the whole zoom small. Then
    it goes back a little earlier. least: the zoom has to stay at least until this frame.
    """
    best, until = _focus(seen, size), None
    if best[0] >= 1 + 0.9 * (size - 1):
        return best, None
    for count in range(1, len(seen)):
        end = seen[-count]["frame"]
        if end < least:
            break
        new = _focus(seen[:-count], size)
        if new[0] > best[0] + 0.03:
            best, until = new, end
    return best, until


def moves(timeline: dict, looks: dict[int, dict], boxes, captions: list[dict] = ()) -> list[dict]:
    """What every zoom does in the edit, in frames of the source video.

    boxes(piece, frame in the piece): the part of the picture that is seen without a zoom.
    boxes.jumps: frames of the source where that part jumps to another place.
    captions: the words of the finished edit: start, until, box (parts of the picture) and dark.
    They are fixed. A zoom that would make one of them hard to read gets another point or is smaller.
    Each move: in, out, size, x and y (the point that stays, as a part of the picture that is
    seen), fall (the frames to go back), and curve. For the curves "hold" and "snap" the frames to
    come (rise), for "push" and "pull" the part of the way at the start and at the end (begin, finish).
    """
    rate, found = Fraction(timeline["rate"]), []
    shortest = round(SHORTEST_PART * rate)
    starts = {zoom["in"] for zoom in timeline.get("zooms", [])}
    ends_of_runs = {last for _, last in _runs(timeline)}
    cuts, cameras = _cuts(looks, boxes), _cameras(looks)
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
            who = zoom.get("who")
            seen = _seen_in(timeline, looks, cameras, boxes, captions, first, last, who)
            early = None
            if zoom["kind"] == "smooth" and len(parts) == 1:
                enough = first + max(round(LENGTHS["smooth"][0] * rate), (last - first) * 2 // 3)
                (size, x, y), early = _without_end(seen, zoom["size"], enough)
            else:
                size, x, y = _focus(seen, zoom["size"])
            last = early or last
            length = last - first
            begin, done = done / whole, done + length
            if size < SMALLEST:
                continue
            move = {"zoom": zoom["id"], "in": first, "out": last, "size": round(size, 4)}
            move |= {"x": round(x, 4), "y": round(y, 4)}
            kind = zoom["kind"]
            # At a cut nothing goes back: the next picture is another one anyway. In the middle of a
            # shot, a picture that jumps back looks like a mistake. Only another camera jumps.
            at_cut = last in cameras or last in starts or last in ends_of_runs or last in cuts
            back = 0 if at_cut or kind in ("angle", "pull") else round(BACK * rate)
            move["fall"] = min(back, round(0.35 * length)) if number == len(parts) - 1 else 0
            if kind in ("push", "pull"):
                move |= {"curve": kind, "begin": round(begin, 4)}
                move["finish"] = round(done / whole, 4)
            else:
                come = {"smooth": GLIDE, "punch": SNAP}.get(kind, 0)
                come = min(round(come * rate), round(0.35 * length)) if number == 0 else 0
                move |= {"curve": "snap" if kind == "punch" else "hold", "rise": come}
            found.append(move)
    return sorted(found, key=lambda move: move["in"])


def part_at(move: dict, number: int) -> float:
    """How much of the zoom is there at this frame of the source: 0 is nothing, 1 is all."""
    first, last = move["in"], move["out"]
    if not first <= number < last:
        return 0.0
    gone = vision.glide_part((last - number) / move["fall"]) if move["fall"] else 1.0
    way = (number - first) / max(1, last - first - 1)
    if move["curve"] in ("hold", "snap"):
        come = min(1.0, (number - first + 1) / move["rise"]) if move["rise"] else 1.0
        # A punch starts fast and stops softly.
        come = 1 - (1 - come) ** 3 if move["curve"] == "snap" else vision.glide_part(come)
        return come * gone * (1 - CREEP + CREEP * way)
    way = vision.glide_part(move["begin"] + (move["finish"] - move["begin"]) * way)
    return gone * (way if move["curve"] == "push" else 1 - way)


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
        glide = "(0.5-0.5*cos(PI*min(1,{})))"
        way = f"{n}/{max(1, length - 1)}"
        if move["curve"] in ("hold", "snap"):
            come = f"({n}+1)/{move['rise']}" if move["rise"] else ""
            if come and move["curve"] == "snap":
                come = f"(1-pow(1-min(1,{come}),3))"
            elif come:
                come = glide.format(come)
            part = f"({1 - CREEP}+{CREEP}*{way})" + (f"*{come}" if come else "")
        else:
            step = move["finish"] - move["begin"]
            part = glide.format(f"{move['begin']}+{step:.6f}*{way}")
            part = part if move["curve"] == "push" else f"(1-{part})"
        if move["fall"]:
            part += "*" + glide.format(f"({length}-{n})/{move['fall']}")

        def edge(side: str, at: int, share: float, part=part, away=away) -> str:
            value = f"{share * away:.6f}*{part}"
            return f"'{side}*(1-{value})'" if at else f"'{side}*{value}'"

        x, y = move["x"], move["y"]
        left, right = edge("W", 0, x), edge("W", 1, 1 - x)
        top, bottom = edge("H", 0, y), edge("H", 1, 1 - y)
        chain += (
            f",perspective=x0={left}:y0={top}:x1={right}:y1={top}:x2={left}:y2={bottom}"
            f":x3={right}:y3={bottom}:interpolation=cubic:eval=frame"
            f":enable='between(n,{start - first},{end - first - 1})'"
        )
        # A bigger picture is softer. This gives back the edges that were there before.
        if move["size"] > 1.1:
            sharp = min(0.7, 1.4 * (move["size"] - 1))
            chain += (
                f",unsharp=5:5:{sharp:.2f}:5:5:0"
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


def _stages(timeline: dict, looks: dict[int, dict], boxes, turns: list = ()) -> list[dict]:
    """Parts without a cut, in frames of the source, with what is good or bad for a zoom there.

    "new": it starts with another camera, not only with a jump in the same picture. "far": the person
    is far away. "looks": (frame, there is a face, there is no sheet or full picture of text).
    "who": the speaker in a picture of several people, or None. turns: see _turns.
    """
    found = []
    cuts, cameras = _cuts(looks, boxes), _cameras(looks)
    usual = []
    for number, (first, last) in enumerate(_runs(timeline)):
        marks = {cut for cut in cuts if first < cut < last}
        marks |= {
            edge for turn in turns for edge in (turn["in"], turn["out"]) if first < edge < last
        }
        edges = [first, *sorted(marks), last]
        for start, end in zip(edges, edges[1:], strict=False):
            here = []
            middle = (start + end) / 2
            who = next((turn["who"] for turn in turns if turn["in"] <= middle < turn["out"]), None)
            far = _far_person(looks, cameras, _around(timeline, looks, start, end), start, end)
            for frame, look in _looks_in(looks, start, end):
                box = _base_box(timeline, frame, boxes)
                text = float(vision._part_of_map(look["text"], *box).mean()) / 255
                face = bool(_people(look, box)) or (
                    frame in far and bool(_people({"faces": [far[frame]]}, box))
                )
                here.append((frame, face, text))
                if face:
                    usual.append(text)
            new = start in cuts or number == 0
            stage = {"in": start, "out": end, "looks": here, "new": new, "far": bool(far)}
            found.append(stage | {"who": None if far else who})
    limit = min(MUCH_TEXT, (sorted(usual)[len(usual) // 2] if usual else 0) + MORE_TEXT)
    for stage in found:
        stage["looks"] = [(frame, face, text < limit) for frame, face, text in stage["looks"]]
    return found


def _turns(talks: list[dict], words: list[dict], rate: Fraction) -> list[dict]:
    """The turns of the speakers, moved to the word with which the new person starts.

    talks: see vision.speakers. It hears only whole seconds.
    """
    found: list[dict] = []
    starts = [word["start"] * rate for word in words]
    for talk in talks:
        talk = dict(talk)
        if found and found[-1]["out"] == talk["in"]:
            near = []
            for number, start in enumerate(starts):
                if abs(start - talk["in"]) <= 1.3 * rate:
                    fresh = not number or words[number - 1]["ends"]
                    near.append((not fresh, abs(start - talk["in"]), start))
            if near:
                edge = max(found[-1]["in"] + 1, min(talk["out"] - 1, round(min(near)[2]) - 2))
                found[-1]["out"] = talk["in"] = edge
        found.append(talk)
    return found


def _is_good(stage: dict, start: int, end: int) -> bool:
    """True when this part of a stage shows a face most of the time, and no sheet.

    Somebody who looks down or to the side for a moment is still there.
    """
    every = [(face, free) for number, face, free in stage["looks"] if start <= number < end]
    faces, free = (sum(values) for values in zip(*every, strict=True)) if every else (0, 0)
    return bool(every) and faces >= 0.6 * len(every) and free >= 0.8 * len(every)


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

    def __init__(self, timeline, words, stages, strength: str, often: str, reach):
        self.timeline, self.words, self.stages = timeline, words, stages
        self.sizes, self.reach, self.strength = STRENGTHS[strength], reach, strength
        self.every, self.gap = OFTEN[often]
        self.rate = Fraction(timeline["rate"])
        self.chosen: list[dict] = []
        self.auto = False
        # So much of the wished zoom has to be possible at a place.
        self.need, self.longest = 0.75, 1.3
        marks = sum(bool(re.search(r"[.?!,;:]", word["text"])) for word in words)
        # Some transcripts have no commas and full stops. Then a rest has to be enough.
        self.marked = marks * 25 >= len(words)

    def stage_at(self, number: int) -> dict | None:
        return next((s for s in self.stages if s["in"] <= number < s["out"]), None)

    def add(self, kind: str, number: int, size=None, gap=None) -> bool:
        """Add a zoom for this word. It ends with a sentence, a comma or a cut, never in between.

        False when there is no good place.
        """
        gap = self.gap if gap is None else gap
        least, most = (round(seconds * self.rate) for seconds in LENGTHS[kind])
        # Many zooms need shorter ones.
        most = min(most, max(round(0.85 * self.every * self.rate), 2 * least))
        # A smooth zoom arrives with the word. A punch is there when the word starts.
        early = {"smooth": 0.3, "punch": 0.04}.get(kind, 0.05)
        first = max(0, round((self.words[number]["start"] - early) * self.rate))
        stage = self.stage_at(first) or self.stage_at(first + round(early * self.rate) + 1)
        if stage is None:
            return False
        soon = round(0.5 * self.rate)
        if first - stage["in"] < soon:
            # So soon after a cut, two changes would follow each other. But a slow move or another
            # distance can start with the cut itself, and a zoom hides a jump in the same picture.
            if kind == "punch" and stage["new"]:
                return False
            first = stage["in"] + (soon if kind == "smooth" and stage["new"] else 0)
        if kind == "pull" and number == 0 and first - stage["in"] < 3 * soon:
            # The opening starts with the first picture, not with the first word.
            first = stage["in"]
        room, last = self._room(first, stage, gap, kind), stage["out"]
        who = stage["who"]
        if self.auto and who is not None and kind != "angle":
            # So much closer, a cut to another camera looks calmer than a move.
            return self.add("angle", number, None, gap)
        if room is None:
            return False
        size = size or self.sizes[kind]
        size = size[0] if isinstance(size, tuple) else size
        if stage["far"]:
            size = round(min(max(size, FAR_MOST), 1 + FAR_MORE * (size - 1)), 2)
        if who is not None:
            # Like a second camera that shows only the person who speaks.
            size = round(max(size, self.near_size(stage, first)), 2)
        ends: dict[int, int] = {}
        for second, quality in _ends_after(self.words, number):
            end = round(second * self.rate)
            # A moment before a cut, the cut itself is the better end.
            end = last if 0 <= last - end < soon else end
            if quality or not self.marked:
                ends[end] = max(quality, ends.get(end, 0))
        ends[last] = 3
        if kind == "pull":
            # It ends with the normal picture, so nobody sees the end.
            ends[min(last, first + most)] = 3
        fits = [end for end in ends if least <= end - first <= self.longest * most and end <= room]
        slow = kind in ("push", "angle", "pull")

        def order(end: int) -> tuple:
            long = end - first
            best = BEST_LENGTH.get(kind, 0) * self.rate
            return long > most, -ends[end], -long if slow else abs(long - best)

        for end in sorted(fits, key=order)[:4]:
            if not _is_good(stage, first, end):
                continue
            # Would the face, a title or the captions make it too small to see?
            if self.reach(kind, first, end, size, who) < 1 + self.need * (size - 1):
                continue
            new = {"in": first, "out": end, "kind": kind, "size": size}
            self.chosen.append(new if who is None else new | {"who": who})
            return True
        return False

    def near_size(self, stage: dict, first: int) -> float:
        """So close that the speaker fills the picture like in a shot of one person."""
        high = self.face_high(stage, first)
        return min(CLOSEST, max(1.35, SPEAKER_FACE[self.strength] / max(0.05, high)))

    def _room(self, first: int, stage: dict, gap: float, kind: str) -> int | None:
        """The last frame where a zoom from here can end, or None when another one is too close."""
        room = stage["out"]
        for zoom in self.chosen:
            # With a cut between them, two zooms can be closer.
            same = stage["in"] <= zoom["in"] < stage["out"]
            if not same and (stage["who"] is not None or zoom.get("who") is not None):
                # The next person speaks: straight from one to the other.
                if zoom["in"] <= first < zoom["out"]:
                    return None
                room = min(room, zoom["in"]) if zoom["in"] > first else room
                continue
            one, two = (zoom["kind"], kind) if zoom["in"] <= first else (kind, zoom["kind"])
            if self.gap < 0.6 and one in ("smooth", "pull") and two in ("smooth", "push"):
                # The first goes back slowly and the second comes slowly. They can touch.
                free = round(0.05 * self.rate)
            else:
                free = round((gap if same else 0.35 * gap) * self.rate)
            if zoom["in"] <= first and zoom["out"] + free > first:
                return None
            if zoom["in"] > first:
                room = min(room, zoom["in"] - free)
        return room


def _ends_after(words: list[dict], number: int) -> list[tuple[float, int]]:
    """(second, how good) where a zoom that starts at this word can end.

    3 is after a sentence, 2 after a comma, 1 before a new part such as "because you ...", and 0 is
    only a short rest in the middle.
    """
    found = []
    for count, word in enumerate(words[number:]):
        if word["run"] != words[number]["run"] or word["start"] - words[number]["start"] > 13:
            break
        after = words[number + count + 1] if number + count + 1 < len(words) else None
        follows = after is not None and after["run"] == word["run"]
        pause = after["start"] - word["end"] if follows else 9.0
        part = follows and count > 1 and pause > 0.1 and _plain(after["text"]) in NEW_PART
        # In "and so I told", the new part starts with "and".
        part = part and _plain(word["text"]) not in NEW_PART
        if not word["rests"] and not part:
            continue
        end = word["end"] + 0.15
        if follows:
            end = max(word["end"], min(end, after["start"] - 0.05))
        marks = re.search(r"([.?!])|[,;:]", word["text"][-2:])
        good = (3 if marks[1] else 2) if marks else 2 if pause > 1 else int(part)
        found.append((end, good))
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
    captions: list[dict] = (),
    talks: list[dict] = (),
) -> list[dict]:
    """Zooms for the whole edit: in, out, kind and size. Empty when no place is good.

    captions: see moves(). With them, a place is only taken when the words leave room for the zoom.
    talks: who speaks when in pictures of several people, see vision.speakers.
    """
    words = heard_words(timeline, lines)
    if not words:
        return []
    if sound is not None and len(sound):
        _loudness(sound, words)
    every = OFTEN[often][0]
    turns = _turns(talks, words, Fraction(timeline["rate"])) if talks else []
    stages = _stages(timeline, looks, boxes, turns)
    cameras = _cameras(looks)

    def reach(which: str, first: int, last: int, size: float, who=None) -> float:
        seen = _seen_in(timeline, looks, cameras, boxes, captions, first, last, who)
        if which != "smooth":
            return _focus(seen, size)[0]
        rate = Fraction(timeline["rate"])
        enough = first + max(round(LENGTHS["smooth"][0] * rate), (last - first) * 2 // 3)
        return _without_end(seen, size, enough)[0][0]

    def face_high(stage: dict, first: int) -> float:
        high = []
        for one in _seen_in(timeline, looks, cameras, boxes, (), first, stage["out"], stage["who"]):
            high += [face[3] - face[1] for face in one["people"]]
        return sorted(high)[len(high) // 2] if high else 0.2

    places = _Places(timeline, words, stages, strength, often, reach)
    places.face_high, places.auto = face_high, kind == "auto"
    rate = places.rate
    seconds = float(sum(s["out"] - s["in"] for s in stages) / rate)
    wanted = max(1, round(seconds / every))
    sentences = _sentences(words)
    if kind in ("auto", "angle"):
        _speakers(places, words, kind)
    if kind in ("auto", "pull"):
        places.add("pull", 0)
    if kind in ("auto", "push"):
        most = wanted if kind == "push" else 1 + int(seconds / (every * 5))
        _calm(places, words, sentences, most)
    if kind == "angle" or (kind == "auto" and _one_camera(stages, rate)):
        _angles(places, words, every, wanted if kind == "angle" else 1 + wanted // 4)
    if kind == "pull":
        for first, _ in sentences:
            if len(places.chosen) < wanted:
                places.add("pull", first)
    if kind in ("auto", "punch", "smooth"):
        _key_words(places, words, kind, wanted)
    _fill(places, words, kind, wanted)
    return sorted(places.chosen, key=lambda zoom: zoom["in"])


def _one_camera(stages: list[dict], rate: Fraction) -> bool:
    """True when most of the edit is long shots, so the picture never changes by itself."""
    whole = sum(stage["out"] - stage["in"] for stage in stages)
    long = sum(s["out"] - s["in"] for s in stages if s["out"] - s["in"] > 12 * rate)
    return long * 2 > whole


def _speakers(places: _Places, words: list[dict], kind: str) -> None:
    """One wide picture of several people looks like several cameras: each one on who speaks.

    Now and then the wide picture stays, so that it is clear who sits where.
    """

    def frame(word: dict) -> int:
        return round((word["start"] - 0.05) * places.rate)

    row = 0
    for stage in places.stages:
        if kind == "auto" and stage["far"]:
            # Someone far away on a stage. Another camera would show them nearer.
            inside = [n for n, word in enumerate(words) if places.stage_at(frame(word)) is stage]
            any(places.add("angle", number) for number in inside[:12])
            row = 0
            continue
        if stage["who"] is None or stage["out"] - stage["in"] < 1.5 * places.rate:
            row = 0
            continue
        if row == 3:
            row = 0
            continue
        inside = (
            number for number, word in enumerate(words) if stage["in"] <= frame(word) < stage["out"]
        )
        first = next(inside, None)
        row = row + 1 if first is not None and places.add("angle", first) else 0


def _calm(places: _Places, words: list[dict], sentences: list, most: int) -> None:
    """A slow push belongs to a long sentence that is said calmly."""

    def excited(part: tuple[int, int]) -> float:
        here = words[part[0] : part[1] + 1]
        return sum(word.get("loud", 0) for word in here) / len(here) - 0.04 * len(here)

    long = [
        part for part in sentences if words[part[1]]["end"] - words[part[0]]["start"] >= CALM_LENGTH
    ]
    added = 0
    for first, _ in sorted(long, key=excited):
        if added >= most:
            return
        added += places.add("push", first)


def _starts(places: _Places, words: list[dict]) -> list[int]:
    """Numbers of the words where something new starts: a sentence, a part of it, or a camera."""
    found, before = [], None
    for number, word in enumerate(words):
        stage = places.stage_at(round(word["start"] * places.rate))
        mark = not number or words[number - 1]["run"] != word["run"]
        mark = mark or bool(re.search(r"[.?!,;:]", words[number - 1]["text"][-2:]))
        if mark or stage is not before or (not places.marked and words[number - 1]["rests"]):
            found.append(number)
        before = stage
    return found


def _angles(places: _Places, words: list[dict], every: float, most: int) -> None:
    """Near, normal, nearer: another distance starts with a sentence, a part of it, or a camera."""
    last, added = -99.0, 0
    near = places.sizes["angle"]
    for first in _starts(places, words):
        start = words[first]["start"] - 0.05
        if added >= most:
            return
        if start - last < min(every, 4.5) * 0.6 and start >= last:
            continue
        if places.add("angle", first, near[added % 2], min(places.gap, 1.2)):
            last, added = places.chosen[-1]["out"] / places.rate, added + 1


def _key_words(places: _Places, words: list[dict], kind: str, wanted: int) -> None:
    """The words that matter most: a punch for a loud one, else a smooth zoom."""
    scores = _scores(words)
    for number in sorted(range(len(words)), key=lambda number: -scores[number]):
        if len(places.chosen) >= wanted or scores[number] < 2:
            return
        places.add(_kind_for(places, words[number], kind), number)


def _kind_for(places: _Places, word: dict, kind: str) -> str:
    if kind != "auto":
        return kind
    which = "punch" if word.get("loud", 0) > 1 else "smooth"
    near = sorted(places.chosen, key=lambda z: abs(z["in"] / places.rate - word["start"]))[:2]
    if len(near) == 2 and all(zoom["kind"] == which for zoom in near):
        # Three times the same is boring.
        return "smooth" if which == "punch" else "punch"
    return which


def _fill(places: _Places, words: list[dict], kind: str, wanted: int) -> None:
    """Long parts without a zoom get one too, until there are as many as the user asked for.

    Each time it takes the word that is farthest from every zoom, and a word that matters before one
    that does not. A word that did not work once never works later, when there is less room.
    """
    scores, starts = _scores(words), set(_starts(places, words))
    near_sizes = places.sizes["angle"]
    # First good places only. Then also longer zooms, and smaller ones.
    for places.need, places.longest in ((0.75, 1.3), (0.5, 1.8)):
        open_words = set(range(len(words)) if kind in ("auto", "punch", "smooth") else starts)
        while open_words and len(places.chosen) < wanted:
            zooms = [(z["in"] / places.rate, z["out"] / places.rate) for z in places.chosen]

            def worth(number: int, zooms=zooms) -> float:
                at = words[number]["start"]
                away = min((max(a - at, at - b, 0) for a, b in zooms), default=9)
                return min(float(away), 9.0) + 0.5 * scores[number]

            number = max(open_words, key=worth)
            open_words.discard(number)
            if kind == "auto":
                kinds = [_kind_for(places, words[number], kind), "smooth", "punch"]
                kinds += ["push"] if number in starts else []
            else:
                kinds = [kind]
            for which in dict.fromkeys(kinds):
                size = near_sizes[len(places.chosen) % 2] if which == "angle" else None
                if places.add(which, number, size, min(places.gap, 1.2) if size else None):
                    break
