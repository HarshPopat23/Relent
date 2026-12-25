"""Split long text at natural boundaries."""

import re

# Each piece is one sentence with the space that follows it.
_SENTENCES = re.compile(r"[^.!?\n]*(?:[.!?\n]+\s*|$)")


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Split text into parts of at most size characters.

    Each part repeats whole sentences from the end of the previous one, up to overlap characters.
    """
    if not 0 <= overlap < size:
        raise ValueError("overlap must be smaller than size")
    pieces = []
    for sentence in _SENTENCES.findall(text):
        # A sentence longer than one part is cut at spaces, or anywhere if it has none.
        while len(sentence) > size:
            cut = sentence.rfind(" ", 1, size) + 1 or size
            pieces.append(sentence[:cut])
            sentence = sentence[cut:]
        if sentence:
            pieces.append(sentence)

    parts, current = [], []
    for piece in pieces:
        if current and sum(map(len, current)) + len(piece) > size:
            parts.append("".join(current).strip())
            while current and (
                sum(map(len, current)) > overlap or sum(map(len, current)) + len(piece) > size
            ):
                current.pop(0)
        current.append(piece)
    if current:
        parts.append("".join(current).strip())
    return [part for part in parts if part]
