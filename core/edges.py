"""Relent AI - Where a clip starts and where it stops.

The model that chooses a topic works with whole passages, so its clips often begin in the middle of
another thought, or stop one line before the point. This code looks at every possible start and
stop near the chosen lines. Simple rules keep it safe: whole sentences, no "Right." at an edge, the
asked length, and close to the topic. Then a local model reads the lines and says where the part
about the request begins and ends. Its answer counts more than the rules.
"""

import json
import os
import re
from typing import NamedTuple

from core.llm import LLM_API_KEY, LLM_BASE_URL, LLMError, Service, chat
from core.passages import _LEADS_ON, _LOST_START
from core.sponsors import advert_lines
from core.thoughts import _DOUBT, _FILLER, PROTECTS, _before, _Lines, whole_thoughts
from core.topic import MAX_SECONDS, Topic

# "lines": one question about the first and the last line. "two": a question for each of them.
# "clips": the model compares whole clips. "trained": one short question for a model that was trained
# with scripts/make_training.py. "off": only the rules.
MODES = ("lines", "two", "clips", "trained", "off")
EDGE_MODE = os.getenv("EDGE_MODE", "").strip().lower() or "lines"
# Another model on the same address for this question. Empty: the model of LLM_MODEL.
EDGE_MODEL = os.getenv("EDGE_MODEL", "").strip()

# How many lines around the chosen ones can be in the clip.
AROUND = 16
SHORTEST, LONGEST = 0.5, 1.25
# A second reading may be a little further from the asked length. The user sees its seconds.
SHORTEST_READ, LONGEST_READ = 0.4, 1.5
# Two passages stay when the request names two things, and together they say this much more of it.
NEEDS_BOTH = 1.4
# What the answer of the model is worth, next to the rules below.
VOTE = 3.0
# And what the first and the last line of a second reading are worth.
SEEN = 1.5
MAX_CLIPS = 5
# The user can pick one of these. With 118 saved requests the first one was good in 55%, and one of
# three in 70%. Without a second reading: 49% and 65%.
VERSIONS = 3
# So many lines must another version be different, at the start and the stop together.
APART = 3
# Learned from 65 clips of 11 videos whose good starts and stops were written down by hand.
RULES = {
    "short_start": -0.33,  # "He did." at the start
    "free_start": 0.34,  # the first sentence needs nothing before it
    "covers": 0.4,  # share of the chosen lines that is in the clip
    "inside": 0.59,  # share of the clip that the chosen lines are
    "says": 0.68,  # words of the request
    "says_share": 0.47,
    "waits": -0.41,  # share of the clip before the topic is named
    "trails": -0.28,  # share of the clip after the topic is named for the last time
    "goes_on": -0.34,  # the next two lines still name the topic
    "start_chosen": 0.61,
    "stop_chosen": 0.76,
    "same_stop": 1.08,
    "start_names": 1.1,
    "stop_names": 0.27,
}

_LINE = {"type": "integer"}
RULES_TEXT = """A good first line:
- the part about the topic begins there, not the end of an earlier topic;
- a viewer who heard nothing before can follow it. When it needs a question, a name or the sentence before it, take that line as the first one.

A good last line:
- the point, the result, the answer or the joke of this part has been said. Do not stop just before it;
- it is not a question without its answer, and not the first sentence of the next topic;
- the next line does not take it back or say that it was a joke."""
LINES_PROMPT = f"""You choose where a short clip of a video starts and stops. You get numbered lines of the transcript with their time in seconds, and what the clip must be about.

{RULES_TEXT}

First write "point": what the speaker says about the topic, in a few words. Then give the number of the first and of the last line. Keep to the length that is asked.

Respond with ONLY a JSON object of this exact shape, nothing else:
{{"point": "he hid his phone and worked better", "first": 12, "last": 19}}
"""
TRAINED_PROMPT = f"""You choose where a short clip of a video starts and stops. You get numbered lines of the transcript with their time in seconds, and what the clip must be about.

{RULES_TEXT}

Give the number of the first and of the last line. Keep to the length that is asked.

Respond with ONLY a JSON object of this exact shape, nothing else:
{{"first": 12, "last": 19}}
"""
CLIPS_PROMPT = f"""These are some versions of one short clip. They start and stop at different places. Choose the best one for a viewer who has not seen the rest of the video.

{RULES_TEXT}

Respond with ONLY a JSON object with the number of the best version, nothing else:
{{"best": 2}}
"""


class Choice:
    """Every possible start and stop for one clip, with the points of the rules."""

    def __init__(self, segments: list[dict], chosen: list[int], request: str, seconds: float):
        self.segments, self.chosen = segments, chosen
        self.request, self.seconds = request, seconds
        self.lines = _Lines(segments)
        self.low = max(0, chosen[0] - AROUND)
        self.high = min(len(segments) - 1, chosen[-1] + AROUND)
        self.pieces = self._pieces()

    def _can_start(self, line: int) -> bool:
        text = self.lines.texts[line]
        return not (self.lines.together(line) or _FILLER.search(text) or _LOST_START.search(text))

    def _can_stop(self, line: int) -> bool:
        text = self.lines.texts[line]
        after = self.lines.texts[line + 1] if line + 1 < len(self.lines.texts) else ""
        # "They say you hit him. Is that true?" must not stop before the question.
        return not (
            self.lines.together(line + 1)
            or _FILLER.search(text)
            or _LEADS_ON.search(text)
            or _DOUBT.search(after)
        )

    def _pieces(self) -> dict[tuple[int, int], float]:
        segments, chosen = self.segments, set(self.chosen)
        topic = Topic(segments, self.request)
        rare = 0.5 * max(topic.worth.values(), default=0)
        names = {word for word, worth in topic.worth.items() if worth >= rare}
        named = [bool(names & set(said)) for said in topic.said]
        adverts = advert_lines(segments)
        if len(adverts & chosen) * 2 > len(chosen):
            adverts = set()
        had = max(1e-6, topic.points(self.chosen))
        whole = sum(segments[n]["end"] - segments[n]["start"] for n in chosen)
        stops = [n for n in range(self.low, self.high + 1) if self._can_stop(n)]
        found = {}
        for first in range(self.low, self.high + 1):
            if not self._can_start(first):
                continue
            begin = segments[first]["start"]
            free = _before(self.lines, first) is None
            short = len(self.lines.sentence(first).split()) < 5
            for last in stops:
                length = segments[last]["end"] - begin
                if last < first or length < self.seconds * SHORTEST:
                    continue
                if length > self.seconds * LONGEST:
                    break
                lines = range(first, last + 1)
                if adverts.intersection(lines):
                    break
                both = sum(segments[n]["end"] - segments[n]["start"] for n in lines if n in chosen)
                says = topic.points(lines)
                spots = [n for n in lines if named[n]]
                facts = {
                    "short_start": short,
                    "free_start": free,
                    "covers": both / whole if whole else 0,
                    "inside": both / length,
                    "says": says / 8,
                    "says_share": min(1.0, says / had),
                    "waits": (segments[spots[0]]["start"] - begin) / length if spots else 1,
                    "trails": (segments[last]["end"] - segments[spots[-1]]["end"]) / length
                    if spots
                    else 1,
                    "goes_on": any(named[last + 1 : last + 3]),
                    "start_chosen": first in chosen,
                    "stop_chosen": last in chosen,
                    "same_stop": last == self.chosen[-1],
                    "start_names": named[first],
                    "stop_names": named[last],
                }
                found[first, last] = sum(RULES[name] * value for name, value in facts.items())
        return found

    def ranked(
        self,
        first: int | None = None,
        last: int | None = None,
        piece: tuple[int, int] | None = None,
        vote: float = VOTE,
        seen: tuple[int, int] | None = None,
    ) -> list[tuple[int, int]]:
        """All pieces, the best first. first, last and piece are what the model said: they add points.

        seen: what a second reading of the video chose.
        """

        def points(edges: tuple[int, int]) -> float:
            votes = (edges[0] == first) + (edges[1] == last) + 2 * (edges == piece)
            again = (edges[0] == seen[0]) + (edges[1] == seen[1]) if seen else 0
            return self.pieces[edges] + vote * votes + SEEN * again

        return sorted(self.pieces, key=points, reverse=True)

    def best(self, **said) -> tuple[int, int] | None:
        return next(iter(self.ranked(**said)), None)

    def versions(self) -> list[tuple[int, int]]:
        """The best pieces that are clearly different: another start or another stop."""
        return sorted(different(self.ranked(), 2)[:MAX_CLIPS])


def different(pieces: list[tuple[int, int]], apart: int) -> list[tuple[int, int]]:
    """Only the pieces that start or stop at another place than every better one."""
    found: list[tuple[int, int]] = []
    for first, last in pieces:
        if all(abs(first - a) + abs(last - b) >= apart for a, b in found):
            found.append((first, last))
    return found


def _service(model: str) -> Service | None:
    return Service(LLM_BASE_URL, LLM_API_KEY, model) if model else None


def _numbers(raw: str, *names: str) -> list[int | None]:
    try:
        data = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
    except ValueError:
        data = None
    data = data if isinstance(data, dict) else {}
    return [data[name] if type(data.get(name)) is int else None for name in names]


def lines_question(choice: Choice, title: str = "") -> str:
    """The lines around the clip, for the question about its first and last line."""
    segments = choice.segments
    begin = segments[choice.low]["start"]
    rows = "\n".join(
        f"[{n + 1}] ({segments[n]['start'] - begin:.0f} s) {segments[n]['text'].strip()}"
        for n in range(choice.low, choice.high + 1)
    )
    return f"{_head(choice, title)}{_length(choice)}\nLines:\n{rows}"


def _head(choice: Choice, title: str) -> str:
    head = f"The video: {title}\n" if title else ""
    return head + f"The clip must be about: {topic_of(choice.request)}\n"


def _length(choice: Choice) -> str:
    return f"The clip should be about {choice.seconds:.0f} seconds long.\n"


def ask(choice: Choice, title: str = "", mode: str = "", model: str = "") -> dict:
    """What the model says about this clip: {"first", "last"} or {"piece"}, or {} without an answer."""
    mode, service = mode or EDGE_MODE, _service(model or EDGE_MODEL)
    if mode == "off" or not choice.pieces:
        return {}
    segments = choice.segments
    head = _head(choice, title)
    if mode == "clips":
        versions = choice.versions()
        if len(versions) < 2:
            return {}
        texts = [
            f"[{number}] " + " ".join(segments[n]["text"].strip() for n in range(a, b + 1))
            for number, (a, b) in enumerate(versions, 1)
        ]
        schema = {
            "type": "object",
            "properties": {"best": {**_LINE, "enum": list(range(1, len(versions) + 1))}},
            "required": ["best"],
            "additionalProperties": False,
        }
        raw = chat(
            CLIPS_PROMPT,
            head + "\n" + "\n\n".join(texts),
            temperature=0,
            json_schema=schema,
            service=service,
        )
        best = _numbers(raw, "best")[0]
        return {"piece": versions[best - 1]} if best and best <= len(versions) else {}

    # The model can only answer with lines that the rules allow.
    starts = sorted({first for first, _ in choice.pieces})
    stops = sorted({last for _, last in choice.pieces})
    said = lines_question(choice, title)
    # A trained model answers at once. The others first say what the clip is about.
    point = {} if mode == "trained" else {"point": {"type": "string"}}

    def question(names: dict[str, list[int]], more: str) -> list[int | None]:
        schema = {
            "type": "object",
            "properties": {
                **point,
                **{
                    name: {**_LINE, "enum": [n + 1 for n in allowed]}
                    for name, allowed in names.items()
                },
            },
            "required": [*point, *names],
            "additionalProperties": False,
        }
        raw = chat(
            LINES_PROMPT if point else TRAINED_PROMPT,
            said.replace("\nLines:\n", f"{more}\nLines:\n", 1),
            temperature=0,
            json_schema=schema,
            service=service,
        )
        found = zip(_numbers(raw, *names), names.values(), strict=True)
        return [n - 1 if n is not None and n - 1 in allowed else None for n, allowed in found]

    if mode == "two":
        first = question({"first": starts}, 'Give only "point" and "first".\n')[0]
        if first is None:
            return {}
        after = sorted({last for a, last in choice.pieces if a == first})
        more = f'The clip starts with line {first + 1}. Give only "point" and "last".\n'
        return {"first": first, "last": question({"last": after}, more)[0]}
    first, last = question({"first": starts, "last": stops}, "")
    if first is not None and last is not None and last < first:
        return {}
    return {"first": first, "last": last}


def passages(lines: list[int]) -> list[list[int]]:
    found: list[list[int]] = []
    for n in lines:
        if found and n == found[-1][-1] + 1:
            found[-1].append(n)
        else:
            found.append([n])
    return found


def one_place(
    segments: list[dict], chosen: list[int], request: str, seconds: float | None
) -> Choice | None:
    """The part of the video where a clip without cuts can be. None when the cuts have to stay."""
    if not chosen or not seconds or seconds > MAX_SECONDS:
        return None
    parts = passages(chosen)
    if len(parts) > 1:
        # "What blackmail and pro bono mean" needs two places. Most requests need only one.
        topic = Topic(segments, request)
        two = re.search(r"\band\b", request, re.IGNORECASE)
        if two and topic.points(chosen) > NEEDS_BOTH * max(map(topic.points, parts)):
            return None
    choices = [Choice(segments, part, request, seconds) for part in parts]
    choices = [choice for choice in choices if choice.pieces]
    return max(choices, key=lambda choice: max(choice.pieces.values()), default=None)


class Version(NamedTuple):
    """One clip that the user can pick."""

    lines: list[int]
    # {added line: why it is there}
    added: dict[int, str]
    # True when only a second reading of the video chose it.
    read: bool = False


def _pieces(
    segments: list[dict],
    chosen: list[int],
    request: str,
    seconds: float | None,
    title: str,
    seen: tuple[int, int] | None = None,
) -> list[tuple[int, int]]:
    """The best places to start and stop, clearly different ones, or [] when the cuts have to stay."""
    choice = one_place(segments, chosen, request, seconds)
    if choice is None:
        return []
    try:
        said = ask(choice, title)
    except LLMError:
        said = {}
    return different(choice.ranked(**said, seen=seen), APART)


def clip_versions(
    segments: list[dict],
    chosen: list[int],
    request: str,
    seconds: float | None,
    title: str = "",
    readings: tuple[tuple[int, int], ...] = (),
) -> list[Version]:
    """Up to three versions of the clip, the best first.

    The last step before the user sees it. Only one question for the model, for all versions.
    readings: the first and last line that other readings of the video chose, the best model first.
    They can be at another place, so they come before the smaller changes of the first version.
    """
    # A reading that is too short still says something about the first or the last line.
    pieces = _pieces(segments, chosen, request, seconds, title, readings[0] if readings else None)
    made = [Version(*_kept(segments, piece)) for piece in pieces[:1]]
    if not made and chosen:
        made = [Version(*whole_thoughts(segments, chosen))]
    made += [
        Version(*_kept(segments, piece), read=True)
        for piece in readings
        if _fits(segments, piece, seconds)
    ]
    made += [Version(*_kept(segments, piece)) for piece in pieces[1:]]
    found: list[Version] = []
    for version in made:
        edges = version.lines[0], version.lines[-1]
        others = [(other.lines[0], other.lines[-1]) for other in found]
        if len(different([*others, edges], APART)) > len(others):
            found.append(version)
        if len(found) == VERSIONS:
            break
    return found


def _kept(segments: list[dict], piece: tuple[int, int]) -> tuple[list[int], dict[int, str]]:
    return whole_thoughts(segments, list(range(piece[0], piece[1] + 1)), PROTECTS)


def _fits(segments: list[dict], piece: tuple[int, int], seconds: float | None) -> bool:
    """A reading of one short line, or of half the video, is not a version to choose."""
    if not seconds:
        return True
    length = segments[piece[1]]["end"] - segments[piece[0]]["start"]
    return seconds * SHORTEST_READ <= length <= seconds * LONGEST_READ


def finish_clip(
    segments: list[dict], chosen: list[int], request: str, seconds: float | None, title: str = ""
) -> tuple[list[int], dict[int, str]]:
    """(the final lines of the clip, {added line: why}), without the other versions."""
    return clip_versions(segments, chosen, request, seconds, title)[0][:2]


def without_length(request: str) -> str:
    """ "why hard work is a myth, 1 minute" without its length."""
    return re.sub(r",?\s*\b\d+[\s-]*(?:seconds?|secs?|minutes?|mins?|s)\b", "", request).strip()


def topic_of(request: str) -> str:
    """ "30 second clip about the gym" becomes "the gym"."""
    words = without_length(request)
    lower = words.lower()
    return words[len("clip about ") :] if lower.startswith("clip about ") else words
