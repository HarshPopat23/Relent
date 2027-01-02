"""Find words that the speech model probably wrote wrong, and listen to them again.

Nearly every wrong word that a viewer notices is no English word at all: "Morganen", "unbefriended".
So only words that are not in the list are heard again, in a few seconds of sound around them. A
second model that is asked about every word would also "correct" many right ones.
"""

import gzip
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

from core import corrections
from utils.ffmpeg import run_ffmpeg

WORD_FILE = Path(__file__).with_name("english_words.txt.gz")
# MIT license. About 1 GB, downloaded once, and only when the user asks for it.
SECOND_MODEL = "onnx-community/whisper-large-v3-turbo"
SECOND_FILES = ("config.json", "vocab.json", "added_tokens.json")
SECOND_FILES += ("onnx/encoder_model_int8.onnx", "onnx/decoder_model_merged_int8.onnx")
SECOND_BYTES = 1_040_000_000
# A download that gets nothing for so many seconds is started again. It goes on where it stopped.
STUCK, TRIES = 60.0, 6
# The second model always works through 30 seconds, also when there are only 12. So several places go
# in one piece of sound, with a short silence between them.
ROOM, GAP = 29.0, 0.6
# More strange words than this are not mistakes but another subject, or another language.
MAX_WORDS = 25
# The seconds before and after the word that are heard again. The second model takes three places at
# once. With more sound around a word it hears better, so a word that is still unsure gets that.
AROUND, AROUND_SECOND = (3.5,), (4.2, 6.0)
# How much the letters of the new words must be like the old one.
ALIKE = 0.6
# "NPR", "ADHD": nobody can say from the letters whether these are right. "O'Connell", "McDonald": names.
_SHORT_NAME = re.compile(r"^\W*[A-Z](?:[.&]?[A-Z]){1,4}(?:'?s)?\W*$")
_IRISH = re.compile(r"^\W*(?:O['\u2019]|Mc|Mac)[A-Z][a-z]{2,}(?:['\u2019]s)?\W*$")


@lru_cache(maxsize=1)
def _list() -> frozenset[str]:
    with gzip.open(WORD_FILE, "rt", encoding="utf-8") as file:
        return frozenset(file.read().split())


def _plain(word: str) -> str:
    # "matinée" is in the list without the accent.
    letters = unicodedata.normalize("NFD", word.replace("\u2019", "'"))
    letters = "".join(letter for letter in letters if not unicodedata.combining(letter))
    return re.sub(r"[^\w'&-]", "", letters).lower().strip("'-")


def is_known(word: str, also: frozenset[str] = frozenset()) -> bool:
    """True for an English word, a usual name, a number, or a word in also."""
    several = re.split(r"[\s\u2026/]+|\.{2,}|--+|\u2014", word)
    if len(several) > 1:
        # A corrected word can have a space in it: "Morgan in". And speech stops: "success...this".
        return all(is_known(part, also) for part in several)
    plain = _plain(word)
    words = _list()
    if _SHORT_NAME.match(word) or _IRISH.match(word):
        return True
    if (
        len(plain) < 2
        or not re.search(r"[a-z]", plain)
        or re.search(r"\d", plain)
        or plain in words
        or plain in also
    ):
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
    return found if len({_plain(one["was"]) for one in found}) <= MAX_WORDS else []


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


def _second_folder() -> Path | None:
    """Where the second model is on this computer. None when a file is missing. Needs no internet."""
    from huggingface_hub import try_to_load_from_cache

    files = [try_to_load_from_cache(SECOND_MODEL, name) for name in SECOND_FILES]
    if not all(isinstance(file, str) and Path(file).is_file() for file in files):
        return None
    return Path(files[0]).parent


def _have_second_model() -> bool:
    return _second_folder() is not None


def _download_folder() -> Path:
    from huggingface_hub import constants

    return Path(constants.HF_HUB_CACHE) / f"models--{SECOND_MODEL.replace('/', '--')}"


def _bytes_in(folder: Path) -> int:
    total = 0
    for file in folder.glob("blobs/*"):
        try:
            total += file.stat().st_size
        except OSError:
            # It got its final name in this moment.
            pass
    return total


def _download_command() -> list[str]:
    code = "import sys; from huggingface_hub import snapshot_download as get; "
    code += "get(sys.argv[1], allow_patterns=sys.argv[2:])"
    return [sys.executable, "-c", code, SECOND_MODEL, *SECOND_FILES]


def _fetch(report) -> None:
    """Download the second model, with progress. It goes on by itself after a break.

    Another process does it, so that the user can stop it at any time.
    """
    folder, size = _download_folder(), f"{SECOND_BYTES / 1e6:.0f} MB"
    there = next(path for path in (folder, *folder.parents) if path.exists())
    missing = SECOND_BYTES - _bytes_in(folder)
    if shutil.disk_usage(there).free < missing + 300_000_000:
        raise ValueError(
            f"The second speech model needs {missing / 1e9 + 0.3:.1f} GB on {there.anchor or there}, and "
            f"there are only {shutil.disk_usage(there).free / 1e9:.1f} GB. Make room there, or write "
            "HF_HOME=another folder in the .env file and start Relent again."
        )
    for turn in range(TRIES):
        with tempfile.TemporaryFile() as log:
            process = subprocess.Popen(_download_command(), stdout=log, stderr=log)
            try:
                before, moved = -1, time.monotonic()
                while process.poll() is None:
                    now = _bytes_in(folder)
                    if now != before:
                        before, moved = now, time.monotonic()
                    elif time.monotonic() - moved > STUCK:
                        break
                    part = min(0.99, now / SECOND_BYTES)
                    again = f" (try {turn + 1})" if turn else ""
                    report(
                        f"Downloading the second model, only once: {now / 1e6:.0f} of {size}{again}",
                        0.05 + 0.85 * part,
                    )
                    time.sleep(0.5)
            finally:
                if process.poll() is None:
                    process.kill()
                process.wait()
            if process.returncode == 0:
                return
            log.seek(0)
            last = log.read().decode("utf-8", "replace").strip().splitlines()[-1:]
        time.sleep(min(10, 2 * turn))
    print(f"Could not download the second speech model: {' '.join(last)[:300]}")
    raise ValueError(
        "The second speech model could not be downloaded. Is the internet working? What is there "
        "already is kept, so try again later and it goes on from there."
    )


@lru_cache(maxsize=1)
def _second_model():
    import onnx_asr

    try:
        # With the folder it does not ask the internet for anything.
        return onnx_asr.load_model(
            SECOND_MODEL,
            path=_second_folder(),
            quantization="int8",
            providers=["CPUExecutionProvider"],
        )
    except Exception as exc:
        raise ValueError(
            "The second speech model could not be loaded. The first time it needs the internet and "
            f"about 1 GB of space. ({type(exc).__name__})"
        ) from exc


def _load_second() -> float:
    """Loading takes longer than listening to a few words. So the user sees it. Returns the seconds."""
    began = time.monotonic()
    _second_model()
    took = time.monotonic() - began
    print(f"Loaded the second speech model in {took:.1f} s.")
    return took


def _hear(path: str, second: bool) -> str:
    if second:
        return str(_second_model().recognize(path, language="en"))
    from core.transcriber import transcribe_chunk

    return " ".join(line["text"] for line in transcribe_chunk(path, 0.0))


def _sound(video_path: str, parts: list[tuple[float, float]], path: str) -> None:
    """These parts of the video after each other, with a short silence between them."""
    command, names = [], []
    for number, (start, end) in enumerate(parts):
        command += ["-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", video_path]
        names.append(f"[{number}:a:0]aresample=16000,apad=pad_dur={GAP}[part{number}]")
    if len(parts) > 1:
        joined = "".join(f"[part{number}]" for number in range(len(parts)))
        joined = f"{';'.join(names)};{joined}concat=n={len(parts)}:v=0:a=1[all]"
        command += ["-filter_complex", joined, "-map", "[all]"]
    command += ["-vn", "-ac", "1", "-ar", "16000", path]
    run_ffmpeg(command, "The sound of this video cannot be read.")


def _together(places: list[dict], room: float) -> list[list[dict]]:
    """Groups of places that fit in one piece of sound."""
    groups, used = [], 0.0
    for place in places:
        long = place["end"] - place["start"] + GAP
        if not groups or used + long > room:
            groups.append([])
            used = 0.0
        groups[-1].append(place)
        used += long
    return groups


def places_of(lines: list[dict], found: list[dict], around: float) -> list[dict]:
    """The sound around each word of found. "number" is its place in found."""
    every = [
        (number, place, word[0], word[1], word[2])
        for number, line in enumerate(lines)
        for place, word in enumerate(line.get("words") or [])
    ]
    places = []
    for number, one in enumerate(found):
        index = next((i for i, w in enumerate(every) if w[:2] == (one["line"], one["word"])), None)
        if index is None:
            continue
        start, end = max(0.0, every[index][2] - around), every[index][3] + around
        near = [i for i, word in enumerate(every) if start <= word[2] and word[3] <= end]
        if index in near:
            words = [every[i][4] for i in near]
            place = {"number": number, "start": start, "end": end}
            places.append({**place, "words": words, "at": near.index(index)})
    return places


def hear_places(video_path: str, places: list[dict], about: str, second: bool, report) -> dict:
    """{number of the place: what compare says}"""
    # The first model is quick, and it hears one place at a time best.
    groups, answers = _together(places, ROOM if second else 0.0), {}
    for count, group in enumerate(groups):
        report(count, len(groups))
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "part.wav")
            _sound(video_path, [(place["start"], place["end"]) for place in group], path)
            again = _hear(path, second)
        words, first = [word for place in group for word in place["words"]], 0
        for place in group:
            answers[place["number"]] = compare(words, first + place["at"], again, about)
            first += len(place["words"])
    return answers


def listen(
    video_path: str, lines: list[dict], found: list[dict], about: str, second: bool, report
) -> list[dict]:
    """Hear these words again: each one gets "result", see compare, and "text", the whole new word."""
    from core import transcriber

    answers = dict.fromkeys(range(len(found)), ("unsure", None))
    try:
        if second and places_of(lines, found, AROUND_SECOND[0]):
            if not _have_second_model():
                _fetch(report)
            report("Loading the second model", 0.08)
            _load_second()
        began, heard = time.monotonic(), 0
        for turn, around in enumerate(AROUND_SECOND if second else AROUND):
            places = [
                place
                for place in places_of(lines, found, around)
                if answers[place["number"]][0] == "unsure"
            ]
            heard += len(places)
            text = "Listening to unsure words once more" if turn else "Listening again"

            def tell(count, groups, text=text, low=0.1 + 0.5 * turn):
                report(f"{text}: {count + 1} of {groups}", low + 0.45 * count / groups)

            answers |= hear_places(video_path, places, about, second, tell)
        if heard:
            model = "second" if second else "first"
            took = time.monotonic() - began
            print(
                f"The {model} model listened to {heard} place{'s' * (heard > 1)} in {took:.1f} s."
            )
    finally:
        transcriber.unload_transcribers()
        _second_model.cache_clear()
    result = []
    for number, one in enumerate(found):
        kind, text = answers[number]
        if text:
            # The signs around the word stay: '"Morganen?' becomes '"Morgan in?'.
            before, _, after = corrections.parts(one["was"])
            text = f"{before}{text}{after}"
        result.append({**one, "result": kind, "text": text})
    return result
