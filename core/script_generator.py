import json
import math
import re
import sys
from collections import Counter
from collections.abc import Callable

from core.embeddings import EmbeddingError, embed_documents, embed_query
from core.llm import LLMError, chat
from core.passages import (
    TOP_SCORE,
    choose_passages,
    split_passages,
    worth_from_marks,
    worth_from_scores,
)
from core.topic import NO_TOPIC, keep_to_topic, stem

# Ensure UTF-8 output
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def safe_print(text: str = "") -> None:
    try:
        print(text)
    except Exception:
        try:
            encoding = sys.stdout.encoding or "utf-8"
            print(str(text).encode(encoding, errors="replace").decode(encoding, errors="replace"))
        except Exception:
            pass


_LINE_IDS = {"type": "array", "items": {"type": "integer"}}
SELECTION_SCHEMA = {
    "type": "object",
    "properties": {"best": _LINE_IDS, "good": _LINE_IDS},
    "required": ["best", "good"],
    "additionalProperties": False,
}


SCORE_SCHEMA = {
    "type": "object",
    "properties": {
        "subject": {"type": "string"},
        "scores": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "integer"}, "score": {"type": "integer"}},
                "required": ["id", "score"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["subject", "scores"],
    "additionalProperties": False,
}


class ReelSelectionError(Exception):
    """A reel request that cannot be fulfilled, with a message safe to show the user."""


# Commands the reel selector cannot perform. It only picks transcript segments by topic.
_UNSUPPORTED_EDIT = re.compile(
    r"^\s*(?:please\s+)?(?:"
    r"(?:remove|delete|strip|cut\s+out|trim|get\s+rid\s+of)\b.*\b"
    r"(?:silences?|pauses?|dead\s+air|filler(?:\s+words?)?|noise|mistakes?|(?:first|last)\s+\d+)\b"
    r"|(?:cut|trim|clip|keep|remove|delete)\b.*\b\d{1,2}:\d{2}\b"
    r")",
    re.IGNORECASE,
)


def _reject_unsupported_edit(user_request: str) -> None:
    if _UNSUPPORTED_EDIT.search(user_request):
        raise ReelSelectionError(
            "This picks moments by topic. To remove pauses or filler words, use the Edit tab. "
            "Here, describe a topic, for example "
            "'60 second reel about pricing'."
        )


# The LLM never writes new text and never orders a story. It only marks lines. The script is
# built later by joining the chosen lines, so every word is from the video.
SELECTOR_SYSTEM_PROMPT = """You help cut a short video from a longer one. You mark the transcript lines that matter.

Each line looks like:
[ID] (duration_seconds) text

Read all the lines first. Then mark lines for the user's request:
- "best": lines that directly tell or answer what the user asked for. Mark the whole story or argument, from the line where it begins to the line where it ends, not only its strongest sentence.
- "good": lines that clearly support it, such as a reason, an example or a result.
- Leave out everything else: greetings, other topics, and lines that only share a word with the request.
- Use only the given IDs. Put an ID in one list only.
- If nothing matches the request, return two empty lists.

Respond with ONLY a JSON object of this exact shape, nothing else:
{"best": [4, 5, 6, 7], "good": [12, 13]}
"""

SCORE_SYSTEM_PROMPT = """You help choose the parts of a long video for a short one. You score every passage.

First write "subject": what exactly the user wants to see, in a few words. If the request is about a person, the subject is that person's own life and actions.

Use the title and description of the video to work out who is speaking. The speaker says "I" and "my". When the user asks about the speaker, stories told with "I", "my mother" or "my family" are directly about the subject, even when the name is never said. Advice to "you" is not.

Then give every passage a score from 0 to 10:
- 9 or 10: it is directly about the subject and must be in the short video.
- 6 to 8: it clearly helps to tell the subject.
- 3 to 5: it is only loosely related.
- 0 to 2: it is about something else.

Be strict. General advice, greetings and stories about other people are about something else, unless the user asked for them. Most passages in a long video should get a low score. Compare the passages with each other before you score. Score every ID once.

Respond with ONLY a JSON object of this exact shape, nothing else:
{"subject": "how the bridge was built", "scores": [{"id": 0, "score": 2}, {"id": 1, "score": 9}]}
"""

RANK_SCHEMA = {
    "type": "object",
    "properties": {"ranking": _LINE_IDS},
    "required": ["ranking"],
    "additionalProperties": False,
}

RANK_SYSTEM_PROMPT = """These passages of one video are the finalists for a short video. Put them in order.

The best passage is the one that viewer must hear if the short video could have only one passage: it says the exact thing the user asked for, most directly. A passage that only prepares for it or shares its general topic comes later.

Use the title and description of the video to work out who is speaking. The speaker says "I" and "my".

Respond with ONLY a JSON object with the passage IDs, best first, nothing else:
{"ranking": [3, 0, 2, 1]}
"""

# How much transcript one scoring request may hold. It must fit in a small model's memory
# of 4,096 tokens, together with the instructions and the answer.
MAX_SCORING_CHARACTERS = 10500
MAX_FINALISTS = 10
# The edges of a chat edit. Parts of up to SHORT_PART lines keep every marked line.
SHORT_PART = 5
CORE_SHARE = 0.7
# A later line that names the topic belongs to it, at most NAMED_GAP lines away.
NAMED_GAP = 3
MAX_NAMED_LINES = 2
RARE_WORD_SHARE = 0.05
MAX_CONTENDERS = 40
# How many passages the model reads again when it found nothing, and the score that is a yes.
SECOND_LOOK = 4
CLEAR_YES = 7

# How much over the requested duration we allow before we stop adding segments.
DURATION_TOLERANCE = 0.15

# Split the transcript into chunks of at most this many segments per LLM call.
# Smaller/coder models lose instruction-following over long inputs, and a
# 15-20 min video can easily produce 150+ segments in one prompt.
MAX_SEGMENTS_PER_CALL = 60


def _format_segments_for_prompt(segments: list[dict]) -> str:
    lines = []
    for i, seg in enumerate(segments):
        duration = round(seg["end"] - seg["start"], 1)
        lines.append(f"[{i}] ({duration}s) {seg['text']}")
    return "\n".join(lines)


_NUMBER = r"(?<![\w.:])(\d+(?:\.\d+)?)"
_GAP = r"[\s\-\u2010-\u2013]*"
_MINUTES = r"(?:minutes?|mins?)"
_SECONDS = r"(?:seconds?|secs?|s)"
_DURATION = re.compile(
    rf"{_NUMBER}{_GAP}(?:{_MINUTES}|m(?=\s*\d)){_GAP}(?:and\s+)?(\d+(?:\.\d+)?){_GAP}{_SECONDS}\b"
    rf"|{_NUMBER}{_GAP}({_MINUTES}|{_SECONDS})\b"
)
# "the first 30 seconds" is a position in the source, and "the 90s" is a decade.
_NOT_A_LENGTH = re.compile(r"\b(?:first|last|the)\s+$")


def _parse_target_seconds(user_request: str) -> float | None:
    """Read the requested reel length, or None when the request does not state one."""
    text = user_request.lower()
    for match in _DURATION.finditer(text):
        before = _NOT_A_LENGTH.search(text[: match.start()])
        if before and (before.group().strip() != "the" or match.group(4) == "s"):
            continue
        minutes, seconds, value, unit = match.groups()
        if minutes is not None:
            total = float(minutes) * 60 + float(seconds)
        else:
            total = float(value) * (60 if unit.startswith("m") else 1)
        if total > 0:
            return total
    return None


def _duration_hint(target_seconds: float | None) -> str:
    if target_seconds is None:
        return "No specific duration requested — pick a concise set covering the topic."
    return f"Target total duration: approximately {int(target_seconds)} seconds."


def _find_int_list_anywhere(parsed) -> list[int] | None:
    """Small/coder models don't always use the exact key name we asked for
    (segment_ids). Instead of failing silently, walk the parsed JSON and use
    the first list made up entirely of ints, wherever it is."""
    if isinstance(parsed, list) and all(isinstance(x, int) for x in parsed):
        return parsed

    if isinstance(parsed, dict):
        # Prefer the exact key first.
        if "segment_ids" in parsed and isinstance(parsed["segment_ids"], list):
            candidate = parsed["segment_ids"]
            if all(isinstance(x, int) for x in candidate):
                return candidate
        # Otherwise take the first list-of-ints value, whatever it's called.
        for value in parsed.values():
            if isinstance(value, list) and value and all(isinstance(x, int) for x in value):
                return value

    return None


def _extract_id_list_ordered(raw: str, max_id: int) -> list[int]:
    """Parse the LLM's JSON output, keeping ID order (relevance order) and
    dropping any invalid/duplicate/out-of-range IDs."""
    ids = None

    try:
        parsed = json.loads(raw)
        ids = _find_int_list_anywhere(parsed)
    except json.JSONDecodeError:
        pass

    if ids is None:
        # Last-resort fallback: pull the first [...] looking array out of the
        # raw text, in case the model wrapped valid JSON in prose despite
        # format="json" (some models still do this).
        match = re.search(r"\[[\s\d,]*\]", raw)
        if match:
            try:
                candidate = json.loads(match.group(0))
                if all(isinstance(x, int) for x in candidate):
                    ids = candidate
            except json.JSONDecodeError:
                pass

    if ids is None:
        safe_print(
            f"⚠️ Reel selector: could not extract any segment IDs. Raw model output was:\n{raw[:500]}"
        )
        raise ReelSelectionError(
            "The AI model returned an unreadable selection. Try again or use a larger model."
        )

    seen = set()
    clean_ids = []
    for i in ids:
        if isinstance(i, int) and 0 <= i <= max_id and i not in seen:
            seen.add(i)
            clean_ids.append(i)

    return clean_ids


def _read_marks(raw: str, max_id: int) -> tuple[list[int], list[int]]:
    """Read the marked line IDs. Small models sometimes return one plain list instead of two."""

    def valid(ids) -> list[int]:
        return [i for i in ids if type(i) is int and 0 <= i <= max_id]

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict) and isinstance(parsed.get("best"), list):
        good = parsed.get("good")
        return valid(parsed["best"]), valid(good if isinstance(good, list) else [])
    return _extract_id_list_ordered(raw, max_id), []


def _mark_batch(
    segments: list[dict], user_request: str, target_seconds: float | None
) -> tuple[list[int], list[int]]:
    """Ask the model to mark the best and good lines of one batch."""
    raw = chat(
        SELECTOR_SYSTEM_PROMPT,
        f"User request: {user_request}\n{_duration_hint(target_seconds)}\n\n"
        f"Transcript segments:\n{_format_segments_for_prompt(segments)}",
        temperature=0,
        json_schema=SELECTION_SCHEMA,
    )
    return _read_marks(raw, max_id=len(segments) - 1)


def _question(user_request: str, video_title: str, texts: list[str]) -> str:
    title = f"The video: {video_title}\n" if video_title else ""
    passages = "\n\n".join(f"[{number}] {text}" for number, text in enumerate(texts))
    return f"{title}User request: {user_request}\n\nPassages:\n{passages}"


def _score_batch(texts: list[str], user_request: str, video_title: str = "") -> dict[int, int]:
    """Ask the model to score the passages of one batch. Returns {position in batch: score}."""
    raw = chat(
        SCORE_SYSTEM_PROMPT,
        _question(user_request, video_title, texts),
        temperature=0,
        json_schema=SCORE_SCHEMA,
    )
    try:
        rows = json.loads(raw)["scores"]
        return {
            row["id"]: min(10, max(0, row["score"]))
            for row in rows
            if type(row["id"]) is int and type(row["score"]) is int and 0 <= row["id"] < len(texts)
        }
    except (ValueError, KeyError, TypeError):
        return {}


def _rank(texts: list[str], user_request: str, video_title: str = "") -> list[int]:
    """Ask the model to put the finalists in order. Returns [] when the answer is not usable."""
    raw = chat(
        RANK_SYSTEM_PROMPT,
        _question(user_request, video_title, texts),
        temperature=0,
        json_schema=RANK_SCHEMA,
    )
    try:
        ranking = json.loads(raw)["ranking"]
        return [i for i in dict.fromkeys(ranking) if type(i) is int and 0 <= i < len(texts)]
    except (ValueError, KeyError, TypeError):
        return []


_TERM = re.compile(r"[a-z]+(?:'[a-z]+)?")


def _topic_words(text: str) -> list[str]:
    """Words and pairs of words. A pair such as "give up" says more than its two words."""
    # "Give me a clip" is a command, but "give up" is a topic.
    plain = re.sub(r"\bgive me\b", " ", text.lower().replace("\u2019", "'"))
    words = [stem(word) for word in _TERM.findall(plain)]
    pairs = [f"{a} {b}" for a, b in zip(words, words[1:], strict=False)]
    return [word for word in words if word not in NO_TOPIC] + [
        pair for pair in pairs if not set(pair.split()) <= NO_TOPIC
    ]


def _says_it(texts: list[str], request: str) -> int | None:
    """The passage that uses the same expression as the request most often, such as "give up"."""
    wanted = {
        pair for pair in _topic_words(request) if " " in pair and not set(pair.split()) & NO_TOPIC
    }
    hits = [sum(word in wanted for word in _topic_words(text)) for text in texts]
    # An expression that is everywhere says nothing about where to look.
    if not any(hits) or sum(map(bool, hits)) > max(3, len(texts) // 5):
        return None
    return max(range(len(texts)), key=lambda number: hits[number])


def _same_words_order(texts: list[str], request: str) -> list[int]:
    """Passages that share rare words with the request, best first."""
    said = [Counter(_topic_words(text)) for text in texts]
    spread = Counter(word for words in said for word in words)
    worth = {
        word: math.log((len(texts) + 1) / spread[word])
        for word in set(_topic_words(request))
        if spread[word]
    }
    points = [
        sum(worth[word] * min(2, words[word]) for word in worth)
        / math.sqrt(20 + sum(words.values()))
        for words in said
    ]
    return sorted((i for i, value in enumerate(points) if value > 0), key=lambda i: -points[i])


def _same_meaning_order(texts: list[str], request: str) -> list[int]:
    """Passages by meaning, with the small search model. Empty when it is not available."""
    try:
        wanted, found = embed_query(request), embed_documents(texts)
    except EmbeddingError:
        return []

    def likeness(vector: list[float]) -> float:
        size = math.sqrt(sum(x * x for x in vector)) or 1
        return sum(a * b for a, b in zip(vector, wanted, strict=True)) / size

    points = [likeness(vector) for vector in found]
    return sorted(range(len(texts)), key=lambda i: -points[i])


def _both_prefer(
    segments: list[dict], user_request: str, video_title: str
) -> Callable[[list[int], range], bool]:
    """Do the search by meaning and the model both take the other place for this request?"""

    def prefers(chosen: list[int], place: range) -> bool:
        both = sorted((list(chosen), list(place)))
        new = both.index(list(place))
        texts = [" ".join(segments[n]["text"].strip() for n in lines) for lines in both]
        # The search is fast, so the model is asked only when it can still decide something.
        if _same_meaning_order(texts, user_request)[:1] != [new]:
            return False
        try:
            return _rank(texts, user_request, video_title)[:1] == [new]
        except LLMError:
            return False

    return prefers


def _agreed_order(orders: list[list[int]], count: int) -> list[int]:
    """One order from several. A place near the top of any list counts most (rank fusion)."""
    points = [0.0] * count
    for order in orders:
        for place, number in enumerate(order):
            points[number] += 1 / (place + 3)
    return sorted((i for i in range(count) if points[i]), key=lambda i: -points[i])


def _even_batches(texts: list[str]) -> list[list[int]]:
    """Split passages into batches of about equal size, so no batch has too few to compare."""
    count = -(-sum(map(len, texts)) // MAX_SCORING_CHARACTERS) or 1
    while True:
        share = sum(map(len, texts)) / count
        batches: list[list[int]] = [[] for _ in range(count)]
        size = 0
        for number, text in enumerate(texts):
            batches[min(count - 1, int((size + len(text) / 2) / share))].append(number)
            size += len(text)
        batches = [batch for batch in batches if batch]
        if all(
            len(batch) == 1 or sum(len(texts[i]) for i in batch) <= MAX_SCORING_CHARACTERS
            for batch in batches
        ):
            return batches
        count += 1


def _score_passages(
    segments: list[dict],
    parts: list[range],
    user_request: str,
    target_seconds: float | None,
    video_title: str = "",
) -> dict[int, int]:
    """Score every passage of the video. Returns {} when the model's answer is not usable."""
    texts = [" ".join(segments[i]["text"].strip() for i in part) for part in parts]
    lengths = [segments[part[-1]]["end"] - segments[part[0]]["start"] for part in parts]
    wanted = target_seconds or 60.0

    batches = _even_batches(texts)
    scores: dict[int, int] = {}
    for batch in batches:
        answer = _score_batch([texts[number] for number in batch], user_request, video_title)
        scores.update({batch[position]: score for position, score in answer.items()})
    # A model that skips many passages did not follow the task, so its scores are not safe to use.
    if len(scores) < len(parts) * 0.7:
        return {}

    # Compare the best passages directly when they come from different batches, or when a
    # generous model gave high scores to much more speech than the reel can hold.
    top = max(scores.values())
    order = sorted(scores, key=lambda number: (-scores[number], number))
    finalists = [number for number in order if scores[number] >= max(4, top - 3)]
    if len(finalists) > MAX_FINALISTS:
        # Of equal scores, the passages that share words with the request go first.
        shared = {n: place for place, n in enumerate(_same_words_order(texts, user_request))}
        finalists.sort(key=lambda n: (-scores[n], shared.get(n, len(texts)), n))
    crowded = sum(lengths[number] for number in finalists) > wanted * 1.5
    if len(finalists) < 2 or not (crowded or len(batches) > 1):
        return scores

    def ranked(numbers: list[int]) -> list[int]:
        """Rank as many passages as one request can hold. Returns passage numbers, best first."""
        fitting: list[int] = []
        for number in numbers:
            if sum(len(texts[n]) for n in [*fitting, number]) <= MAX_SCORING_CHARACTERS:
                fitting.append(number)
        fitting.sort()
        chosen = [texts[number] for number in fitting]
        order = _rank(chosen, user_request, video_title)
        if order:
            # Two simple searches help: the same words, and the same meaning. The model counts
            # twice, except when its scores are low. Then it was not sure itself.
            others = [_same_words_order(chosen, user_request)]
            others += [_same_meaning_order(chosen, user_request)]
            order = _agreed_order([*[order] * (2 if top >= 7 else 1), *others], len(chosen))
        return [fitting[position] for position in order]

    # A long video can have many equal favourites. Qualifying rounds give all of them a chance.
    if len(finalists) > MAX_FINALISTS:
        contenders = sorted(finalists[:MAX_CONTENDERS])
        groups = -(-len(contenders) // MAX_FINALISTS)
        winners = [
            ranked(contenders[start::groups])[: MAX_FINALISTS // groups] for start in range(groups)
        ]
        finalists = [number for group in winners for number in group] or finalists[:MAX_FINALISTS]
    ranking = ranked(finalists)
    if len(ranking) < 2:
        return scores
    # A small model can overlook the passage that says the very words of the request.
    said = _says_it(texts, user_request)
    if said is not None and lengths[said] <= wanted * 1.2:
        ranking = [said, *(number for number in ranking if number != said)]
    safe_print(f"Finalists, best first: {ranking}")

    scores = {number: min(score, 4) for number, score in scores.items()}
    filled = 0.0
    for number in ranking:
        # Enough passages for the requested length get full worth. The next ones can only extend them.
        scores[number] = 10 if filled < wanted else 5 if filled < wanted * 2 else 4
        filled += lengths[number]
    scores[ranking[0]] = TOP_SCORE
    return scores


def _second_look(
    segments: list[dict], parts: list[range], user_request: str, video_title: str
) -> dict[int, int]:
    """Scores after a low score for the whole video, or {} when the topic is not there.

    Among many passages a small model can overlook one. So it reads the few passages again that
    are closest to the request in words and in meaning. Only a clear yes counts.
    """
    texts = [" ".join(segments[i]["text"].strip() for i in part) for part in parts]
    orders = [_same_words_order(texts, user_request), _same_meaning_order(texts, user_request)]
    few = sorted(_agreed_order(orders, len(texts))[:SECOND_LOOK])
    if not few:
        return {}
    answer = _score_batch([texts[number] for number in few], user_request, video_title)
    if max(answer.values(), default=0) < CLEAR_YES:
        return {}
    safe_print(f"Second look: { {few[n]: score for n, score in answer.items()} }")
    return dict.fromkeys(range(len(parts)), 0) | {few[n]: score for n, score in answer.items()}


def _mark_lines(
    segments: list[dict], lines: list[int], user_request: str, target_seconds: float | None
) -> tuple[set[int], set[int]]:
    best: set[int] = set()
    good: set[int] = set()
    for start in range(0, len(lines), MAX_SEGMENTS_PER_CALL):
        batch = lines[start : start + MAX_SEGMENTS_PER_CALL]
        batch_best, batch_good = _mark_batch(
            [segments[i] for i in batch], user_request, target_seconds
        )
        best.update(batch[i] for i in batch_best)
        good.update(batch[i] for i in batch_good)
    return best, good


def find_topic(
    segments: list[dict],
    topic: str,
    video_title: str = "",
    max_share: float = 0.5,
    others: bool = False,
) -> list[tuple[range, int, bool]]:
    """Every part of the video about one topic: (line numbers, score, sure). Used by chat edits.

    It works like the choice of a clip, but it takes only what clearly fits, of any length.
    others: when the scores are not clear, also return places that share words with the topic.
    """
    parts = split_passages(segments)
    texts = [" ".join(segments[i]["text"].strip() for i in part) for part in parts]
    request = f"the part about {topic}"
    scores: dict[int, int] = {}
    for batch in _even_batches(texts):
        answer = _score_batch([texts[number] for number in batch], request, video_title)
        scores.update({batch[position]: score for position, score in answer.items()})
    # Never say "it is not there" when the model did not read everything.
    if len(scores) < len(parts) * 0.7:
        raise ReelSelectionError("The AI model did not read the whole video. Try again.")
    top = max(scores.values())
    if top >= 7:
        chosen = sorted(number for number, score in scores.items() if score >= max(7, top - 1))
    elif top >= 4:
        # A small model can be too careful. Then the words of the topic have to be there too.
        same = [n for n in _same_words_order(texts, topic) if scores.get(n, 0) >= 4]
        chosen = sorted(same[:3])
    else:
        chosen = []
    if not chosen:
        return []
    if sum(len(texts[n]) for n in chosen) > max_share * sum(map(len, texts)):
        raise ReelSelectionError(
            f"Nearly the whole video could be about “{topic}”. Say more exactly which part you mean."
        )
    found = _topic_lines(segments, parts, chosen, scores, request)
    if others and top < 9:
        more = [n for n in _same_words_order(texts, topic) if n not in chosen][:2]
        taken = {line for lines, _ in found for line in lines}
        extra = _topic_lines(segments, parts, sorted(more), scores, request) if more else []
        extra = [(lines, score) for lines, score in extra if not taken & set(lines)]
    else:
        extra = []
    return [(lines, score, score >= 7) for lines, score in found] + [
        (lines, score, False) for lines, score in extra
    ]


def _exact_edges(segments: list[dict], lines: range, best: set[int], topic: str) -> range:
    """Leave out what only supports the topic, and add the next lines that still name it.

    The model finds the right place, but it often begins too early or stops too soon.
    """
    core = range(min(best), max(best) + 1)
    # One line alone is seldom a whole part, so then the supporting lines stay.
    if len(lines) > SHORT_PART and 1 < len(core) <= CORE_SHARE * len(lines):
        lines = core
    # Only words that are rare in this video say where its topic is.
    said = [set(_topic_words(line["text"])) for line in segments]
    limit = max(3, len(segments) * RARE_WORD_SHARE)
    names = {word for word in _topic_words(topic) if 0 < sum(word in s for s in said) <= limit}
    last = lines[-1]
    for _ in range(MAX_NAMED_LINES):
        close = range(last + 1, min(len(segments), last + NAMED_GAP + 1))
        last = max((n for n in close if said[n] & names), default=last)
    return range(lines[0], last + 1)


def _topic_lines(
    segments: list[dict], parts: list[range], chosen: list[int], scores: dict[int, int], topic: str
) -> list[tuple[range, int]]:
    """The exact lines about the topic in and around the chosen passages, with their score."""
    # A story can begin or end just outside the passage, so show the lines around it too.
    near = sorted(
        {
            line
            for number in chosen
            for line in range(
                max(0, parts[number][0] - 4), min(len(segments), parts[number][-1] + 5)
            )
        }
    )
    numbered = [{**line, "line": number} for number, line in enumerate(segments)]
    best, good = _mark_lines(numbered, near, topic, None)
    marked = sorted(best | good)
    if not best:
        marked = best = [line for number in chosen for line in parts[number]]
        best = set(best)
    ranges: list[list[int]] = []
    for line in marked:
        # One line between marked lines belongs to the same story, and so does all that is between
        # them in the same passage.
        last = ranges[-1][1] if ranges else -9
        if line - last <= 2 or any(last in parts[n] and line in parts[n] for n in chosen):
            ranges[-1][1] = line
        else:
            ranges.append([line, line])
    found = []
    for first, last in ranges:
        lines = range(first, last + 1)
        if not best & set(lines):
            continue
        lines = _exact_edges(segments, lines, best & set(lines), topic)
        inside = [n for n in chosen if set(parts[n]) & set(lines)]
        found.append((lines, max((scores[n] for n in inside), default=0)))
    return found


def describe_range(start: float, end: float, segments: list[dict], info: dict) -> str:
    """Return a factual reason for one kept range based only on real selector output."""
    if info.get("topic"):
        return "The words of your request are said here"
    parts = info.get("parts") or []
    scores = info.get("scores") or {}
    if not scores or not parts:
        return "Marked directly for your request"
    overlapping = []
    for number, part in enumerate(parts):
        p_start = segments[part[0]]["start"]
        p_end = segments[part[-1]]["end"]
        if min(p_end, end) > max(p_start, start):
            overlapping.append(scores.get(number, 0))
    if not overlapping:
        return "Selected for your request"
    best = max(overlapping)
    if best >= TOP_SCORE:
        return f"Ranked first of {len(parts)} passages"
    return f"Scored {min(10, best)} out of 10 for your request"


def select_segments_with_info(
    segments: list[dict], user_request: str, video_title: str = ""
) -> tuple[list[dict], dict]:
    """Same selection as select_segments_for_request, plus passage scores for factual reasons.

    info["model_lines"] are the lines before the check of the topic, and info["topic"] says why
    that check moved the clip: "words", "late", "agreed" or "" when it did not.
    """
    picked, info = _select_by_scores(segments, user_request, video_title)
    lines = [line["line"] for line in picked]
    kept, reason = keep_to_topic(
        segments,
        lines,
        user_request,
        _parse_target_seconds(user_request),
        _both_prefer(segments, user_request, video_title),
    )
    if reason:
        safe_print(f"Moved to the lines about the request ({reason}): {kept[0]} to {kept[-1]}")
        picked = [{**segments[number], "line": number} for number in kept]
    return picked, {**info, "model_lines": lines, "topic": reason}


def _select_by_scores(
    segments: list[dict], user_request: str, video_title: str
) -> tuple[list[dict], dict]:
    if not segments:
        return [], {"parts": [], "scores": {}}
    # The cutter needs these numbers: a pause between lines that follow each other stays in.
    segments = [{**line, "line": number} for number, line in enumerate(segments)]

    _reject_unsupported_edit(user_request)
    target_seconds = _parse_target_seconds(user_request)
    limit = None if target_seconds is None else target_seconds * (1 + DURATION_TOLERANCE)
    parts = split_passages(segments)
    scores = _score_passages(segments, parts, user_request, target_seconds, video_title)

    if not scores:
        safe_print("⚠️ The AI model did not score the passages, so lines are marked directly.")
        marks = _mark_lines(segments, list(range(len(segments))), user_request, target_seconds)
        worth = worth_from_marks(len(segments), *marks)
        return choose_passages(segments, worth, limit, target_seconds), {
            "parts": parts,
            "scores": {},
        }

    safe_print(f"Passage scores: {[scores.get(number, 0) for number in range(len(parts))]}")
    top = max(scores.values())
    if top <= 2:
        scores = _second_look(segments, parts, user_request, video_title)
        if not scores:
            return [], {"parts": parts, "scores": {}}
        top = max(scores.values())

    likely = [
        i
        for number, part in enumerate(parts)
        if scores.get(number, 0) >= max(3, top - 4)
        for i in part
    ]
    try:
        best, good = _mark_lines(segments, likely, user_request, target_seconds)
    except ReelSelectionError:
        best, good = set(), set()  # the passage scores are enough
    worth = worth_from_scores(len(segments), parts, scores, best, good)
    return choose_passages(segments, worth, limit, target_seconds), {
        "parts": parts,
        "scores": scores,
    }


def select_segments_for_request(
    segments: list[dict], user_request: str, video_title: str = ""
) -> list[dict]:
    """
    Choose the transcript lines for a reel, e.g. for "script about GSoC, 2 minutes".

    1. The model scores every passage, then puts the best ones in order.
    2. It marks lines inside the best passages only.
    3. Code finds the whole passages worth most that fit the requested length.

    Returns the lines UNMODIFIED, in video order, ready for video_clipper.build_reel().
    """
    selected, _ = select_segments_with_info(segments, user_request, video_title)
    return selected


def build_script_text(selected_segments: list[dict]) -> str:
    """The script is just the verbatim, in-order text of the selected segments —
    every single word necessarily comes from the transcript, because nothing
    here is generated."""
    return " ".join(seg["text"].strip() for seg in selected_segments).strip()
