"""Find the lines of an advert that the speaker reads in the middle of a video.

These are simple word checks. One word such as "free trial" is not enough, because a video about
business says it too. An advert says several of them close together.
"""

import re

# Together in one advert: at least this much, with not more seconds than this between two hits.
ENOUGH = 3
NEAR_SECONDS = 45.0
# The words before the first hit that already name the product: "With HelloFresh."
LEAD_LINES = 3

_SURE = re.compile(
    r"\b(?:brought\s+to\s+you\s+by|sponsor(?:ed|ing)?\s+(?:by|of|for)\s+(?:this|today|the)|"
    r"(?:this|today[\u2019']?s|our)\s+(?:episode[\u2019']?s\s+|video[\u2019']?s\s+)?sponsors?|"
    r"(?:episode|video|podcast|show)\s+is\s+sponsored|promo\s+code|"
    r"(?:use|with|enter)\s+(?:my\s+|the\s+|our\s+)?code\b|(?:discount|offer|coupon)\s+code)",
    re.IGNORECASE,
)
_LIKELY = re.compile(
    r"\b(?:delivered\s+(?:right\s+|straight\s+)?to\s+your\s+(?:door(?:step)?|home)|"
    r"(?:percent|%)\s+off\s+(?:your|the|when|with|at)|\d+\s*%\s+off|free\s+shipping|"
    r"cancel\s+any\s?time|money[\s-]?back\s+guarantee|"
    r"link\s+(?:is\s+)?in\s+(?:the|my|our)\s+(?:description|bio|show\s+notes)|"
    r"(?:dot\s+com|\.com)\s*(?:/|slash)|number\s+one\s+meal\s+kit|"
    r"(?:go|head|head\s+over)\s+to\s+\S+(?:\s\S+)?(?:\.com|\s+dot\s+com))",
    re.IGNORECASE,
)
_WEAK = re.compile(
    r"\b(?:free\s+trial|sign\s+up\s+(?:now|today|at)|\w+\.com|meal\s+kit|skip\s+(?:the\s+)?trips?\s+to|"
    r"your\s+first\s+(?:month|order|box|purchase)|terms\s+(?:and\s+conditions\s+)?apply|"
    r"(?:order|try\s+it|get\s+started)\s+today)\b",
    re.IGNORECASE,
)


def _weight(text: str) -> int:
    return 3 * bool(_SURE.search(text)) + 2 * bool(_LIKELY.search(text)) + bool(_WEAK.search(text))


def _names(text: str) -> set[str]:
    """ "HelloFresh" and "hello fresh" are the same name, so spaces and big letters do not count."""
    return {name.lower() for name in re.findall(r"\b[A-Z]\w{4,}", text)}


def advert_lines(lines: list[dict]) -> set[int]:
    """The numbers of the lines that belong to an advert."""
    hits = [(n, weight) for n, line in enumerate(lines) if (weight := _weight(line["text"]))]
    groups: list[list[tuple[int, int]]] = []
    for hit in hits:
        last = groups[-1][-1][0] if groups else None
        if last is not None and lines[hit[0]]["start"] - lines[last]["end"] <= NEAR_SECONDS:
            groups[-1].append(hit)
        else:
            groups.append([hit])
    found: set[int] = set()
    for group in groups:
        if sum(weight for _, weight in group) < ENOUGH:
            continue
        first, last = group[0][0], group[-1][0]
        said = re.sub(r"\s", "", " ".join(line["text"] for line in lines[first : last + 1])).lower()
        for number in range(first - 1, max(-1, first - 1 - LEAD_LINES), -1):
            if any(name in said for name in _names(lines[number]["text"])):
                first = number
        found.update(range(first, last + 1))
    return found
