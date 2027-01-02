"""Find words that the speech model probably wrote wrong, and listen to them again.

Nearly every wrong word that a viewer notices is no English word at all: "Morganen", "unbefriended".
So only words that are not in the list are heard again, in a few seconds of sound around them. A
second model that is asked about every word would also "correct" many right ones.
"""

import gzip
import re
import tempfile
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

from core import corrections
from utils.ffmpeg import run_ffmpeg

WORD_FILE = Path(__file__).with_name("english_words.txt.gz")
# MIT license. About 1 GB, downloaded once, and only when the user asks for it.
SECOND_MODEL = "onnx-community/whisper-large-v3-turbo"
# More strange words than this are not mistakes but another subject, or another language.
MAX_WORDS = 25
# The seconds before and after the word that are heard again. The second model likes more of them.
AROUND, AROUND_SECOND = 3.5, 6.0
# How much the letters of the new words must be like the old one.
ALIKE = 0.6


@lru_cache(maxsize=1)
def _list() -> frozenset[str]:
    with gzip.open(WORD_FILE, "rt", encoding="utf-8") as file:
        return frozenset(file.read().split())


def _plain(word: str) -> str:
    return re.sub(r"[^\w'&-]", "", word.replace("\u2019", "'")).lower().strip("'-")


def is_known(word: str, also: frozenset[str] = frozenset()) -> bool:
    """True for an English word, a usual name, a number, or a word in also."""
    if len(word.split()) > 1:
        # A corrected word can have a space in it: "Morgan in".
        return all(is_known(part, also) for part in word.split())
    plain = _plain(word)
    words = _list()
    if not re.search(r"[a-z]", plain) or re.search(r"\d", plain) or plain in words or plain in also:
        return True
    parts = [re.sub(r"(n't|'(s|d|ll|re|ve|m)?)$", "", part) for part in re.split(r"[-&]", plain)]
    return all(
        not part or part in words or part in also or (part[-1] == "s" and part[:-1] in words)
        for part in parts
    )


def strange(lines: list[dict], about: str = "", only: list[int] | None = None) -> list[dict]:
    """The words that are in no list: [{"line", "word", "was"}]. about: the title of the video.

    only: the numbers of the lines to look at, for example those that are heard in the edit.
    """
    title = frozenset(_plain(word) for word in re.split(r"[\s|/]+", about)) - {""}
    found = []
    for number in range(len(lines)) if only is None else sorted(only):
        if not 0 <= number < len(lines):
            continue
        for place, word in enumerate(corrections.words_of(lines[number])):
            if not is_known(word, title):
                found.append({"line": number, "word": place, "was": word})
    return found if len(found) <= MAX_WORDS else []


def compare(words: list[str], place: int, again: str, about: str = "") -> tuple[str, str | None]:
    """What the second hearing says about words[place]: ("same" | "other" | "unsure", new words)."""
    old = [_plain(word) for word in words]
    new = [word for word in again.split() if _plain(word)]
    plain = [_plain(word) for word in new]
    title = frozenset(_plain(word) for word in re.split(r"[\s|/]+", about)) - {""}
    for kind, a, b, c, d in SequenceMatcher(None, old, plain, autojunk=False).get_opcodes():
        if not a <= place < b:
            continue
        if kind == "equal":
            return "same", None
        if b - a > 1 or not 1 <= d - c <= 3:
            return "unsure", None
        like = SequenceMatcher(None, old[place], "".join(plain[c:d]), autojunk=False).ratio()
        if like < ALIKE or not all(is_known(word, title) for word in new[c:d]):
            return "unsure", None
        return "other", " ".join(re.sub(r"^\W+|[^\w%]+$", "", word) for word in new[c:d])
    return "unsure", None


@lru_cache(maxsize=1)
def _second_model():
    import onnx_asr

    try:
        return onnx_asr.load_model(
            SECOND_MODEL, quantization="int8", providers=["CPUExecutionProvider"]
        )
    except Exception as exc:
        raise ValueError(
            "The second speech model could not be loaded. The first time it needs the internet and "
            f"about 1 GB of space. ({type(exc).__name__})"
        ) from exc


def _hear(path: str, second: bool) -> str:
    if second:
        return str(_second_model().recognize(path, language="en"))
    from core.transcriber import transcribe_chunk

    return " ".join(line["text"] for line in transcribe_chunk(path, 0.0))


def listen(
    video_path: str, lines: list[dict], found: list[dict], about: str, second: bool, report
) -> list[dict]:
    """Hear these words again: each one gets "result", see compare, and "text", the whole new word."""
    from core import transcriber

    every = [
        (number, place, word[0], word[1], word[2])
        for number, line in enumerate(lines)
        for place, word in enumerate(line.get("words") or [])
    ]
    around, answers = AROUND_SECOND if second else AROUND, []
    try:
        for count, one in enumerate(found):
            report("Listening again", 0.1 + 0.85 * count / len(found))
            index = next(
                (i for i, w in enumerate(every) if w[:2] == (one["line"], one["word"])), None
            )
            if index is None:
                answers.append({**one, "result": "unsure", "text": None})
                continue
            start = max(0.0, every[index][2] - around)
            end = every[index][3] + around
            near = [i for i, word in enumerate(every) if start <= word[2] and word[3] <= end]
            with tempfile.TemporaryDirectory() as folder:
                sound = str(Path(folder) / "part.wav")
                cut = ["-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", video_path]
                cut += ["-vn", "-ac", "1", "-ar", "16000", sound]
                run_ffmpeg(cut, "The sound of this video cannot be read.")
                again = _hear(sound, second)
            words = [every[i][4] for i in near] if index in near else []
            result, text = (
                compare(words, near.index(index), again, about) if words else ("unsure", None)
            )
            if text:
                # The signs around the word stay: '"Morganen?' becomes '"Morgan in?'.
                before, _, after = corrections.parts(one["was"])
                text = f"{before}{text}{after}"
            answers.append({**one, "result": result, "text": text})
    finally:
        transcriber.unload_transcribers()
        _second_model.cache_clear()
    return answers
