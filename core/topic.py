"""Relent AI - Is the clip about what the user asked for?

The small model scores whole passages, and it sometimes overlooks the place that says the very
words of the request. So after the choice, code looks for the place where the rare words of the
request are said together. When they are nearly all there and not in the clip, that place wins.
When it is less clear, the place wins only if the model and the search by meaning both prefer it.
"""

import math
import re
from collections import Counter
from collections.abc import Callable

from core.passages import _LEADS_ON, _LOST_START, sentence_end

# A place says the request for sure from here on. One very rare word is worth about 5.
SURE = 10.0
# Below this, a place shares too little with the request to talk about it.
WEAK = 3.0
# The clip has lost the topic when it has less than this share of what the best place has.
LOST_SHARE = 0.55
SAME_SHARE = 0.95
# Without any help from the model, a place needs this share of the words of the request.
FOUND_SHARE = 0.4
# The first line that names the topic should not come after this share of the clip.
LATE_SHARE = 0.5
# Seconds of speech before the topic is named that cost nothing.
FREE_LEAD_SECONDS = 4.0
SHORTEST, LONGEST = 0.75, 1.15
# Longer clips have several parts, so one place cannot decide.
MAX_SECONDS = 90.0

_TERM = re.compile(r"[a-z]+(?:'[a-z]+)?|\d[\d,.]*\d|\d")
# Words of the request that say nothing about its topic.
NO_TOPIC = set(
    "a an the and or of to in on at for with about from by as is are was were be been it its this"
    " that these those i you he she we they me my your his her our their not no do does did why how"
    " what when where who which should can could will would second seconds minute minutes min sec"
    " clip reel video short part section story stories make create show please want".split()
)
# These describe the wish for a clip and not what is said in it.
_WISH = set(
    "best good great funny funniest interesting important key main moment moments highlight"
    " highlights summary summarize intro introduction hook viral emotional advice tip tips lesson"
    " lessons quote quotes takeaway takeaways point points thing things explain explains explaining"
    " talk talks talking say says saying tell tells telling mean means scene bit speaker guest host"
    " podcast interview episode like get gets getting have has had them him us so if".split()
)


def stem(word: str) -> str:
    """giving, gives, given and give are one word here. This is only used to compare."""
    if word in NO_TOPIC:
        return word
    return re.sub(r"(?<=\w{3})(?:ing|ed|es|en|s|e)$", "", word)[:7]


_NOISE = {stem(word) for word in _WISH} | NO_TOPIC


def _words(text: str) -> list[str]:
    """Words with a meaning, and pairs of them that follow each other."""
    plain = text.lower().replace("\u2019", "'").replace("'s ", " ")
    words = [stem(word) for word in _TERM.findall(plain)]
    pairs = [
        f"{a} {b}"
        for a, b in zip(words, words[1:], strict=False)
        if a not in _NOISE and b not in _NOISE
    ]
    return [word for word in words if word not in _NOISE] + pairs


class Topic:
    """The rare words of one request, and where one transcript says them."""

    def __init__(self, segments: list[dict], request: str):
        self.segments = segments
        # The length of the clip is not its topic.
        request = re.sub(r"\b\d+[\s-]*(?:seconds?|secs?|minutes?|mins?|s)\b", " ", request.lower())
        self.said = [Counter(_words(line["text"])) for line in segments]
        spread = Counter(word for words in self.said for word in words)
        count = len(segments) + 1
        self.asked = set(_words(request))
        self.worth = {w: math.log(count / spread[w]) for w in self.asked if spread[w]}
        self.full = math.log(count) * sum(" " not in word for word in self.asked)
        self.punctuated = sum(sentence_end(x["text"]) for x in segments) >= len(segments) * 0.3

    def points(self, lines) -> float:
        """How much of the request these lines say. Saying a word again adds less each time."""
        return sum(
            worth * (1 - 0.5 ** sum(self.said[n][word] for n in lines))
            for word, worth in self.worth.items()
        )

    def share(self, lines) -> float:
        """The share of the request that these lines say, from 0 to 1."""
        found = sum(
            worth
            for word, worth in self.worth.items()
            if " " not in word and any(self.said[n][word] for n in lines)
        )
        return found / self.full if self.full else 0.0

    def named(self, lines) -> int | None:
        """The first of these lines that says a rare word of the request."""
        rare = 0.5 * max(self.worth.values(), default=0)
        names = {word for word, worth in self.worth.items() if worth >= rare}
        return next((n for n in lines if names & set(self.said[n])), None)

    def late(self, lines: list[int]) -> bool:
        """The clip is one piece, and most of it comes before the topic is named."""
        first = self.named(lines)
        if first is None or lines[-1] - lines[0] + 1 != len(lines):
            return False
        start, end = self.segments[lines[0]]["start"], self.segments[lines[-1]]["end"]
        return self.segments[first]["start"] - start > (end - start) * LATE_SHARE

    def _starts(self, n: int) -> bool:
        before = self.segments[n - 1]["text"] if n else "."
        whole = not self.punctuated or sentence_end(before)
        return n == 0 or (whole and not _LOST_START.search(self.segments[n]["text"].strip()))

    def _ends(self, n: int) -> bool:
        text = self.segments[n]["text"].strip()
        return (not self.punctuated or sentence_end(text)) and not _LEADS_ON.search(text)

    def pieces(self, seconds: float):
        """Every piece of the video of about this length, with whole sentences."""
        for first in range(len(self.segments)):
            if not self._starts(first):
                continue
            start = self.segments[first]["start"]
            for last in range(first, len(self.segments)):
                length = self.segments[last]["end"] - start
                if length > seconds * LONGEST:
                    break
                if length >= seconds * SHORTEST and self._ends(last):
                    yield range(first, last + 1)

    def best_place(self, seconds: float) -> range | None:
        """The piece that says most of the request, and says it early."""
        best, most = None, 0.0
        top = max(self.worth.values(), default=0)
        for lines in self.pieces(seconds):
            points = self.points(lines)
            if points <= 0:
                continue
            wait = self.segments[self.named(lines) or lines[0]]["start"]
            wait -= self.segments[lines[0]]["start"] + FREE_LEAD_SECONDS
            points -= 0.5 * max(0.0, wait) * top / seconds + 0.002 * len(lines)
            if points > most:
                best, most = lines, points
        return best


def keep_to_topic(
    segments: list[dict],
    chosen: list[int],
    request: str,
    seconds: float | None,
    prefers: Callable[[list[int], range], bool],
) -> tuple[list[int], str]:
    """The lines of the clip, or of the place that is really about the request, and the reason.

    chosen: the lines that the model found, or [] when it found nothing.
    prefers(chosen, place): True when the model and the search by meaning both take the place.
    """
    # Without a length, the user may want every part about the topic and not only one place.
    if chosen and seconds is None:
        return chosen, ""
    seconds = seconds or 60.0
    topic = Topic(segments, request)
    if not topic.worth or seconds > MAX_SECONDS:
        return chosen, ""
    place = topic.best_place(seconds)
    if place is None:
        return chosen, ""
    there = topic.points(place)
    sure = there >= SURE and topic.share(place) >= FOUND_SHARE
    if not chosen:
        return (list(place), "words") if sure else ([], "")
    here = topic.points(chosen)
    if here < LOST_SHARE * there and sure:
        return list(place), "words"
    if here >= SAME_SHARE * there:
        if sure and topic.late(chosen) and not topic.late(list(place)):
            return list(place), "late"
        return chosen, ""
    if there >= WEAK and prefers(chosen, place):
        return list(place), "agreed"
    return chosen, ""
