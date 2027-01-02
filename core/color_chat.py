"""Color requests in the chat: "make it warmer", "cinema look", "black and white", "no color".

These commands are short and clear, so no AI model has to guess. split_request() finds the part of a
request that is about color. plan_color() makes an edit for the review, like the other edits.
"""

import re

from core import color

_LOOKS = (
    ("mono", r"black (?:and|&|n) white|b ?[&/] ?w|bw|monochrome|gr[ae]yscale|black-and-white"),
    (
        "cinema",
        r"cinema(?:tic)?|hollywood|teal (?:and|&) orange|like (?:a |in )?(?:movies?|films?|the cinema)"
        r"|(?:movie|film) look",
    ),
    ("moody", r"moody|dramatic|dark (?:look|style|mood)"),
    ("bright", r"bright (?:look|style|colou?rs?)|fresh look|fresh|airy"),
    ("warm", r"warm (?:look|style|colou?rs?|tones?)|cozy|cosy"),
    ("clean", r"clean look|natural (?:look|colou?rs?)"),
)
_LOOK = [(name, re.compile(rf"\b(?:{words})\b", re.I)) for name, words in _LOOKS]
# One word is enough after "make it": "make the video warm".
_SHORT = [
    (
        name,
        re.compile(
            rf"\b(?:make|turn|get) (?:it|this|the (?:\w+ )?(?:video|clip|edit|picture)) (?:look )?(?:{words})[.!]*$",
            re.I,
        ),
    )
    for name, words in (
        ("warm", "warm"),
        ("bright", "bright"),
        ("moody", "dark"),
        ("clean", "clean|natural"),
    )
]
_MUCH = re.compile(r"\b(?:much|a lot|way|very|far)\b", re.I)
_BIT = re.compile(r"\b(?:a bit|a little|slightly|little bit|a touch)\b", re.I)
# (what changes, which way, the words). "too yellow" asks for less of it.
_STEPS = (
    ("warmth", 1, r"warmer|more warm(?:th)?|less (?:cold|cool|blue)|too (?:cold|cool|blue)"),
    ("warmth", -1, r"cooler|colder|less (?:warm|yellow|orange)|too (?:warm|yellow|orange)"),
    ("light", 1, r"brighter|lighter|more (?:bright|light)|less dark|too dark|brighten"),
    ("light", -1, r"darker|less (?:bright|light)|too (?:bright|light)|darken"),
    (
        "strength",
        1,
        r"(?:stronger|more) (?:colou?rs?|look|grade|filter)|(?:colou?rs?|look|grade|filter) stronger"
        r"|more colou?rful",
    ),
    (
        "strength",
        -1,
        r"(?:softer|weaker|less|lighter) (?:colou?rs?|look|grade|filter)"
        r"|(?:colou?rs?|look|grade|filter) (?:softer|weaker|lighter)|less colou?rful",
    ),
)
_STEP = [(name, way, re.compile(rf"\b(?:{words})\b", re.I)) for name, way, words in _STEPS]
_THING = r"colou?r(?:s|ing| ?grad(?:e|ing)| effects?| looks?| filters?)?|grading|filters?"
_OFF = re.compile(
    rf"\b(?:remove|delete|no|without|turn off|switch off|undo|reset|take away|get rid of)"
    rf" (?:all |any |the |this |every )*(?:{_THING})\b|\b(?:original|old) colou?rs?\b|\b(?:{_THING}) off\b",
    re.I,
)
_FIX = re.compile(
    rf"\b(?:fix|correct|repair|improve|auto|match|balance|better) (?:the |my |all |up the )*(?:{_THING}|white balance|light(?:ing)?|exposure)\b"
    rf"|\b(?:{_THING}) (?:correct(?:ion)?|fix|match(?:ing)?)\b|\bwhite balance\b|\bcolou?r grad(?:e|ing)\b",
    re.I,
)
# Words that are about something else: "make the captions brighter", "make the sky darker".
_OTHER = re.compile(
    r"\b(?:captions?|subtitles?|words?|letters?|texts?|fonts?|logo|sky|shirt|eyes?|hair|face|background|wall"
    r"|sound|voice|audio|music|says?|said|talks?|part (?:about|where|with)|about)\b|[\"\u201c]",
    re.I,
)
_JOIN = re.compile(
    r"\s*(?:,\s*(?:and|then)\b|;|\band then\b|\bthen\b|\band\b(?! white)|,|\.(?=\s))\s*", re.I
)


def _about_color(part: str) -> bool:
    if _OTHER.search(part):
        return False
    found = [pattern for _, pattern in [*_LOOK, *_SHORT]] + [step[2] for step in _STEP]
    return any(pattern.search(part) for pattern in [*found, _OFF, _FIX])


def split_request(request: str, is_other) -> tuple[str, str]:
    """(the part about color, the rest): "cut the intro and make it warmer". ("", request) without one.

    is_other(text): True when this part is a clear command of another kind.
    """
    # The word "and" is in some names of looks.
    text = re.sub(r"(?i)\bteal and orange\b", "teal & orange", request)
    parts = [part for part in _JOIN.split(text) if part and part.strip()]
    # "remove the color" is not a cut.
    colors = [
        part for part in parts if _about_color(part) and (_OFF.search(part) or not is_other(part))
    ]
    others = [part for part in parts if part not in colors]
    if not colors or not all(is_other(part) for part in others):
        return "", request
    return ", ".join(colors), ", ".join(others)


def _step(request: str) -> int:
    return 32 if _MUCH.search(request) else 9 if _BIT.search(request) else 18


def plan_color(request: str, timeline: dict) -> tuple[list[dict], str]:
    """Edits for make_proposal, and a reply when there is something to say."""
    now = timeline.get("color")
    if _OFF.search(request):
        if not color.used(timeline):
            return [], "This edit has no color look."
        return [_edit({"type": "color", "look": None}, "Turn the color off")], ""
    new = dict(now or {"look": "clean", "strength": 100, "warmth": 0, "light": 0})
    look = next((name for name, words in [*_LOOK, *_SHORT] if words.search(request)), None)
    if look is None and _FIX.search(request):
        look = new["look"]
    if look and (look != new["look"] or not now):
        new |= {"look": look, "strength": 100 if look == "clean" else color.STRENGTH}
    said = []
    for name, way, words in _STEP:
        if words.search(request):
            least, most = (10, 100) if name == "strength" else (-50, 50)
            new[name] = min(most, max(least, new[name] + way * _step(request)))
            label = {"warmth": ("warmer", "cooler"), "light": ("lighter", "darker")}
            said.append(label.get(name, ("stronger", "softer"))[0 if way > 0 else 1])
    if new == now:
        if look:
            return [], f"The look is {color.NAMES[look]} already."
        return [], "This is as far as it goes."
    name = color.NAMES[new["look"]]
    label = f"Color: {name}" + (f", {', '.join(said)}" if said else "")
    return [_edit({"type": "color", **new}, label)], ""


def _edit(op: dict, label: str) -> dict:
    return {"op": op, "label": label, "reason": "You asked for it."}
