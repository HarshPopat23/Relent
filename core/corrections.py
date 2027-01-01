"""Correct a word that the speech model wrote wrong, for example "Kane" that must be "Caine".

The transcript itself changes, so every caption style, the SRT file, the search and the notes that are
made later use the right word. The times of the words stay as they are.
"""

import re

MAX_LETTERS = 60
MAX_CHANGES = 2000


class CorrectionError(ValueError):
    """A correction that cannot be made, with a message that is safe to show the user."""


class OldWord(CorrectionError):
    """The transcript changed since the user saw it."""


def words_of(line: dict) -> list[str]:
    """The words of a line, one by one. A corrected word can have a space in it: "ice cream"."""
    return [word[2] for word in line["words"]] if line.get("words") else line["text"].split()


def _parts(word: str) -> tuple[str, str, str]:
    """The signs before a word, the word, and the signs after it: '"Mutiny,' has all three."""
    found = re.match(r"^([^\w$€£#@&]*)(.*?)([^\w%]*)$", word, re.DOTALL)
    return found.groups() if found and found[2] else ("", word, "")


def _clean(text) -> str:
    text = " ".join(text.split()) if isinstance(text, str) else ""
    if not re.search(r"\w", text):
        raise CorrectionError("Write the right word.")
    if len(text) > MAX_LETTERS:
        raise CorrectionError(f"A word can have at most {MAX_LETTERS} letters.")
    return text


def _corrected(old: str, core: str, text: str) -> str | None:
    """This word with the correction, or None when it is another word. "Kane's" also counts."""
    before, here, after = _parts(old)
    owner = re.fullmatch(r"(.+?)(['\u2019]s)", here)
    for word, rest in ((here, ""), (owner[1], owner[2]) if owner else ("", "")):
        if not word or word.lower() != core.lower():
            continue
        if word[0].isupper() and core[0].islower():
            # The same word at the start of a sentence.
            text = text[0].upper() + text[1:]
        return f"{before}{text}{rest}{after}"
    return None


def changes_for(lines: list[dict], line: int, word: int, was: str, text: str, everywhere: bool):
    """What to change: [{"line", "word", "was", "text"}]. With everywhere, each place of this word."""
    text = _clean(text)
    if not 0 <= line < len(lines) or not 0 <= word < len(words_of(lines[line])):
        raise OldWord("This word is no longer there. Reload the page.")
    if words_of(lines[line])[word] != was:
        raise OldWord("The transcript changed. Reload the page and try again.")
    before, core, after = _parts(was)
    if " " in text and not lines[line].get("words"):
        raise CorrectionError("Write one word, without a space.")
    # When the user also wrote a sign at the end, such as a question mark, it replaces the old one.
    new = f"{before}{text}{'' if re.search(r'[.,;:!?]$', text) else after}"
    found = [{"line": line, "word": word, "was": was, "text": new}]
    if everywhere:
        bare = re.sub(r"[.,;:!?]+$", "", text)
        for number, one in enumerate(lines):
            for place, old in enumerate(words_of(one)):
                other = None if (number, place) == (line, word) else _corrected(old, core, bare)
                if other and other != old:
                    found.append({"line": number, "word": place, "was": old, "text": other})
    found = [one for one in found if one["text"] != one["was"]]
    if not found:
        raise CorrectionError("This is the same word.")
    if len(found) > MAX_CHANGES:
        raise CorrectionError("This word is in too many places.")
    return found


def apply(result: dict, changes: list[dict]) -> None:
    """Write the changes into a saved result. Nothing is written when one of them does not fit."""
    lines = result.get("segments") or []
    for change in changes:
        number, place = change["line"], change["word"]
        if not 0 <= number < len(lines) or not 0 <= place < len(words_of(lines[number])):
            raise OldWord("This word is no longer there. Reload the page.")
        if words_of(lines[number])[place] != change["was"]:
            raise OldWord("The transcript changed. Reload the page and try again.")
    whole = " ".join(line["text"] for line in lines).strip()
    same = whole == (result.get("transcript") or "").strip()
    for change in changes:
        line, place, was = lines[change["line"]], change["word"], change["was"]
        words = words_of(line)
        joined = " ".join(words) == line["text"]
        if line.get("words"):
            line["words"][place][2] = change["text"]
        words = [*words[:place], change["text"], *words[place + 1 :]]
        if joined:
            line["text"] = " ".join(words)
        else:
            # The line is written a little differently than its words. Find the same one of them.
            before = sum(word == was for word in words[:place])
            places = [found.start() for found in re.finditer(re.escape(was), line["text"])]
            if before < len(places):
                start = places[before]
                line["text"] = (
                    line["text"][:start] + change["text"] + line["text"][start + len(was) :]
                )
    if same:
        result["transcript"] = " ".join(line["text"] for line in lines).strip()


def reverse(changes: list[dict]) -> list[dict]:
    """The changes that take these back."""
    return [{**change, "was": change["text"], "text": change["was"]} for change in changes]
