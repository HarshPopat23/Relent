"""Keep whole thoughts in a clip.

A clip starts and stops where the chosen lines start and stop. The words that explain them are
often one line further: the question, the "if", the name behind "he", or the "but" that takes it
back. In a clip a few seconds more do no harm, but a lost condition does. So this code adds these
lines. It only uses simple word rules, and it may add a line that was not needed.
"""

import re

from core.passages import _LEADS_ON, _LOST_START, MAX_SENTENCE_PAUSE_SECONDS, sentence_end
from core.review import (
    _GOES_ON,
    _NEEDS_BEFORE,
    ANSWER_WORDS,
    CORRECTION_LINES,
    NOT_SAYING,
    OPEN_CONDITION,
    OTHER_VOICE,
    RESULT,
    SHORT_ANSWER,
    TAKES_BACK,
    is_question,
)

# One edge may grow by this much, and all edges together by this share of the clip.
EDGE_SECONDS = 20.0
EXTRA_SHARE = 0.4
MIN_EXTRA_SECONDS = 15.0
STEPS = 8
# "So hygiene, right?" does not answer a question yet.
ANSWER_ENOUGH = 5
# Below this, a passage is too short to lose its first sentence.
MIN_LEFT_SECONDS = 5.0

_THING = (
    r"(?:story|stories|reason|example|idea|question|person|people|man|woman|guy|kid|point|test|"
    r"study|studies|analogy|moment|film|movie|scene|book|rule|problem|answer|number|scenario)"
)
# "I tell you that story": which one? Only the lines before can say it.
_NAMED_BEFORE = re.compile(rf"\b(?:that|this|those|these|such\s+an?)\s+{_THING}\b", re.IGNORECASE)
_STORY = re.compile(r"\b(?:that|this|those|these)\s+stor(?:y|ies)\b", re.IGNORECASE)
_POINTS = re.compile(
    r"^(?:(?:and|but|so|then|because|well|yeah|now|like|okay|right|you\s+know|i\s+mean)[\s,]+)*"
    r"(?:sometimes\b|(?:it|its|this|that|these|those)\b(?![\u2019']?s?\s+(?:important|time|okay|ok|easy|hard|"
    r"possible|true\s+that))|(?:[\w\u2019']+\s+){0,2}(?:he|she|they|his|her|him|their|them)\b)",
    re.IGNORECASE,
)
# "I do that every day" and "Do you think it affects people?" are about something said before.
_SHORT_POINT = re.compile(
    r"\b(?:that|this|it|them)(?:[.!]|\s+(?:every|all|too|again|now|once)\b)", re.I
)
_ASKED_POINT = re.compile(r"^(?:[\w\u2019']+\s+){1,5}(?:it|that|this|they|he|she)\s", re.IGNORECASE)
SHORT_WORDS = 8
# "The fifth way to win, right?" is only the title of what comes next.
_TITLE = re.compile(
    r"\b(?:first|second|third|fourth|fifth|sixth|seventh|next|last|final)\s+"
    r"(?:way|reason|thing|step|rule|point|part|question|one|scenario)\b|"
    r"\bgive\s+(?:you\s+)?(?:an|one|two|three|some)\s+examples?\b",
    re.IGNORECASE,
)
# "People think that it is easy." The next sentence often says that they are wrong.
_OTHERS_THINK = re.compile(
    r"\b(?:people|they|some|everyone|everybody|sometimes\s+you|many)\b.{0,60}\b(?:think|thinks|believe|"
    r"believes|say|says|assume|get\s+(?:that|the)\s+(?:sense|idea|feeling))\b",
    re.IGNORECASE,
)
_REPLY = re.compile(r"\bnot\b|n[\u2019']t\b|\bbut\b|\bno\b|\bwrong\b", re.IGNORECASE)
TITLE_WORDS = 9
# The next sentence limits this one, or tells the other half of it.
_TURNS = re.compile(
    r"^(?:(?:and|well|now|so|yeah|no)[\s,]+)*(?:but|except|unless|although|though|however|"
    r"only|sometimes|even\s+though|even\s+if|not\s+(?:all|every|always)|"
    r"(?:that|it|this)[\u2019']?s\s+not|if\s+(?:you|he|she|they|we|i|it)\b.*\bfirst|"
    r"or\s+(?:not|rather|at\s+least)|at\s+least|instead|otherwise)\b",
    re.IGNORECASE,
)
# The transcript sometimes puts a full stop in the middle: "I give it up." "To look somewhere else."
_FRAGMENT = re.compile(
    r"^(?:with\b|to\s+(?!be\s+(?:honest|clear|fair)\b)|of\s+(?!course\b)|who\b|whose\b|than\b|would\s+be\b|is\b|was\b)",
    re.IGNORECASE,
)
_FILLER = re.compile(
    r"^(?:(?:well|um|uh|and|but|so|okay|ok|right|yeah|yes|no|like|you\s+know|i\s+mean|exactly|"
    r"wow|really|true|mm|hmm)[\s,.?!]*)+$",
    re.IGNORECASE,
)

QUESTION = "the question before it"
CONDITION = "the condition before it"
SENTENCE = "the rest of the sentence"
NAME = "what it is about"
VOICE = "who said it"
ANSWER = "the answer"
REPLY = "the reply to it"
LIMIT = "the sentence that limits it"
POINT = "the point it leads to"
# "He said it. He did it." This can go back for minutes, so it stops after a few sentences.
MOST = {NAME: 3, REPLY: 1}


class _Lines:
    def __init__(self, lines: list[dict]):
        self.lines = lines
        self.texts = [" ".join(line["text"].split()) for line in lines]
        marked = sum(sentence_end(text) for text in self.texts)
        # Without punctuation nobody can see where a sentence ends.
        self.marked = marked >= len(lines) * 0.3

    def together(self, line: int) -> bool:
        """This line goes on with the sentence of the line before it."""
        if not self.marked or not 0 < line < len(self.lines):
            return False
        pause = self.lines[line]["start"] - self.lines[line - 1]["end"]
        return not sentence_end(self.texts[line - 1]) and pause <= MAX_SENTENCE_PAUSE_SECONDS

    def first(self, line: int) -> int:
        while self.together(line):
            line -= 1
        return line

    def last(self, line: int) -> int:
        while self.together(line + 1):
            line += 1
        return line

    def sentence(self, line: int) -> str:
        return " ".join(self.texts[self.first(line) : self.last(line) + 1])

    def real(self, line: int, step: int) -> int | None:
        """The next line in this direction that is more than "Yeah." or "Um"."""
        for number in range(line, line + 3 * step, step):
            if not 0 <= number < len(self.lines):
                return None
            if not _FILLER.search(self.texts[number]):
                return number
        return None

    def answer(self, line: int) -> int:
        """The end of the answer that starts here. Other questions and "Okay." are no answer."""
        said, last = 0, line
        for number in range(line, min(len(self.lines), line + STEPS)):
            last = number
            if not self.texts[number].endswith("?") and not _FILLER.search(self.texts[number]):
                said += len(self.texts[number].split())
            if said >= ANSWER_ENOUGH and not self.together(number + 1):
                break
        return self.last(last)


class _Edge:
    def __init__(self, line: int, back: bool):
        self.line, self.back = line, back
        self.used, self.open = 0.0, True
        self.steps: dict[str, int] = {}


def _before(all_: _Lines, line: int) -> tuple[int, str] | None:
    """The line where the thought of this line begins, when that is earlier."""
    if all_.first(line) < line:
        return all_.first(line), SENTENCE
    if line == 0:
        return None
    text, previous = all_.texts[line], line - 1
    # "Um" and "Okay." are not the start of a passage, so look behind them.
    spoken = all_.real(line, 1)
    asked = all_.real(previous, -1)
    now = all_.texts[spoken] if spoken is not None else text
    if asked is not None and is_question(all_.texts[asked]) and not is_question(now):
        return all_.first(asked), QUESTION
    if SHORT_ANSWER.search(text) and len(text.split()) <= ANSWER_WORDS:
        return all_.first(previous), QUESTION
    said = all_.sentence(previous)
    if OPEN_CONDITION.search(said) and RESULT.search(now):
        return all_.first(previous), CONDITION
    if OTHER_VOICE.search(all_.texts[previous]):
        return all_.first(previous), VOICE
    whole = all_.sentence(line)
    if _FRAGMENT.search(whole) and not whole.endswith("?"):
        return all_.first(previous), SENTENCE
    if (
        _POINTS.search(whole)
        or _LOST_START.search(whole)
        or _GOES_ON.search(whole)
        or _NEEDS_BEFORE.search(whole)
        or _NAMED_BEFORE.search(whole)
        or (
            len(whole.split()) <= SHORT_WORDS
            and _SHORT_POINT.search(whole)
            and not OTHER_VOICE.search(whole)
        )
        or (whole.endswith("?") and _ASKED_POINT.search(whole))
    ):
        return all_.first(previous), NAME
    return None


def _after(all_: _Lines, line: int) -> tuple[int, str] | None:
    """The line where the thought of this line ends, when that is later."""
    if all_.last(line) > line:
        return all_.last(line), SENTENCE
    if line + 1 >= len(all_.texts):
        return None
    if is_question(all_.texts[line]):
        return all_.answer(line + 1), ANSWER
    title = _TITLE.search(all_.texts[line]) and len(all_.texts[line].split()) <= TITLE_WORDS
    if title or _LEADS_ON.search(all_.texts[line]):
        return all_.last(line + 1), POINT
    said = " ".join(all_.texts[max(0, all_.first(line) - 1) : line + 1])
    if _OTHERS_THINK.search(said) and not _OTHERS_THINK.search(all_.texts[line + 1]):
        answer = all_.real(line + 1, 1)
        if answer is not None and not _REPLY.search(all_.texts[line]):
            return all_.last(answer), REPLY
    for number in range(line + 1, min(len(all_.texts), line + 1 + CORRECTION_LINES)):
        text = all_.texts[number]
        near = all_.real(line + 1, 1) == number and _TURNS.search(text)
        if near or TAKES_BACK.search(text) or NOT_SAYING.search(text):
            return all_.last(number), LIMIT
    return None


def whole_thoughts(lines: list[dict], kept: list[int]) -> tuple[list[int], dict[int, str]]:
    """(the kept lines with what they need, {added line: why}). kept: line numbers in order.

    A first sentence like "I tell you that story", whose story is too long to add, is left out.
    """
    if not kept:
        return [], {}
    all_ = _Lines(lines)
    inside, why = set(kept), {}

    def seconds(first: int, last: int) -> float:
        return lines[last]["end"] - lines[first]["start"]

    spoken = sum(lines[n]["end"] - lines[n]["start"] for n in inside)
    room = max(MIN_EXTRA_SECONDS, spoken * EXTRA_SHARE)

    def step(edge: _Edge) -> None:
        """Add what this edge needs next, and stop it when that is nothing or too much."""
        nonlocal room
        found = (_before if edge.back else _after)(all_, edge.line)
        edge.open = False
        if found is None:
            return
        target, reason = found
        edge.steps[reason] = edge.steps.get(reason, 0) + 1
        if edge.steps[reason] > MOST.get(reason, STEPS):
            return
        new = range(target, edge.line) if edge.back else range(edge.line + 1, target + 1)
        new = [n for n in new if n not in inside]
        cost = sum(lines[n]["end"] - lines[n]["start"] for n in new)
        if cost > room or edge.used + cost > EDGE_SECONDS:
            return
        edge.used, room = edge.used + cost, room - cost
        inside.update(new)
        why.update(dict.fromkeys(new, reason))
        # Where two passages meet, nothing is missing any more.
        edge.open, edge.line = len(new) == abs(target - edge.line), target

    def runs() -> list[tuple[int, int]]:
        found: list[list[int]] = []
        for n in sorted(inside):
            if found and n == found[-1][1] + 1:
                found[-1][1] = n
            else:
                found.append([n, n])
        return [(first, last) for first, last in found]

    edges = []
    for first, last in runs():
        later = all_.last(first) + 1
        can_start_later = (
            later <= last
            and seconds(later, last) >= MIN_LEFT_SECONDS
            and _before(all_, later) is None
        )
        # A whole story is too long to add, so its last words would only confuse.
        if can_start_later and _STORY.search(all_.sentence(first)):
            inside.difference_update(range(first, later))
            first = later
        edges += [_Edge(last, False), _Edge(first, True)]
    # Every edge gets its first need before another edge gets its second one.
    for _ in range(STEPS):
        for edge in edges:
            if edge.open:
                step(edge)
    return sorted(inside), {n: reason for n, reason in why.items() if n in inside}


def also_kept(start: float, end: float, lines: list[dict], added: dict[int, str]) -> str:
    """ ". Longer, to keep the question before it", for the reason of one passage in seconds."""
    inside = [n for n in sorted(added) if start <= (lines[n]["start"] + lines[n]["end"]) / 2 <= end]
    reasons = list(dict.fromkeys(added[n] for n in inside))
    return f". Made longer to keep {' and '.join(reasons)}" if reasons else ""
