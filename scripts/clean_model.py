"""Take the unused prediction block out of a trained Qwen3.5 .gguf file.

python scripts/clean_model.py MODEL.gguf NEW.gguf

Qwen3.5 has one extra block at the end. It only makes a computer guess the next words faster, and
Relent does not use it. Some versions of Ollama cannot load a file that has it, so add_model.py uses
this by itself after an error. The answers of the model stay the same without it. The old file is not changed. No extra package is needed.
"""

import struct
import sys
from pathlib import Path

SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
STRING, ARRAY, UINT32 = 8, 9, 4
PIECE = 1 << 24


def _number(file, form: str) -> int:
    return struct.unpack(f"<{form}", file.read(struct.calcsize(form)))[0]


def _string(file) -> bytes:
    return file.read(_number(file, "Q"))


def _packed(text: bytes) -> bytes:
    return struct.pack("<Q", len(text)) + text


def _value(file, kind: int) -> bytes:
    """One value, as it is in the file."""
    if kind == STRING:
        return _packed(_string(file))
    if kind == ARRAY:
        inner, count = _number(file, "I"), _number(file, "Q")
        head = struct.pack("<IQ", inner, count)
        if inner in SIZES:
            return head + file.read(SIZES[inner] * count)
        return head + b"".join(_value(file, inner) for _ in range(count))
    return file.read(SIZES[kind])


def _shorter(value: bytes, count: int) -> bytes:
    """The first items of a list of numbers."""
    inner, had = struct.unpack("<IQ", value[:12])
    count = min(had, count)
    return struct.pack("<IQ", inner, count) + value[12 : 12 + SIZES[inner] * count]


def clean(old: Path, new: Path) -> int:
    """Write the file without the extra block. Returns how many parts were left out."""
    if new.exists() and new.samefile(old):
        raise SystemExit("Give the new file another name.")
    with old.open("rb") as file:
        if file.read(4) != b"GGUF":
            raise SystemExit(f"{old} is not a .gguf file.")
        version, tensors, count = struct.unpack("<IQQ", file.read(20))
        facts = {}
        for _ in range(count):
            name = _string(file)
            kind = _number(file, "I")
            facts[name] = kind, _value(file, kind)
        parts = []
        for _ in range(tensors):
            name = _string(file)
            shape = file.read(4)
            shape += file.read(8 * struct.unpack("<I", shape)[0])
            parts.append((name, shape + file.read(4), _number(file, "Q")))

        def fact(name: bytes, missing: int) -> int:
            return struct.unpack("<I", facts[name][1])[0] if name in facts else missing

        step = fact(b"general.alignment", 32)
        begin = (file.tell() + step - 1) // step * step
        whole = old.stat().st_size - begin
        family = _text(facts[b"general.architecture"][1])
        blocks, extra = (
            fact(family + b".block_count", 0),
            fact(family + b".nextn_predict_layers", 0),
        )
        if not extra:
            return 0
        if parts and max(where for _, _, where in parts) >= whole:
            raise SystemExit(f"{old} is not complete. Download it again.")
        keep = blocks - extra
        facts[family + b".block_count"] = UINT32, struct.pack("<I", keep)
        del facts[family + b".nextn_predict_layers"]
        layers = family + b".attention.recurrent_layers"
        if layers in facts:
            facts[layers] = ARRAY, _shorter(facts[layers][1], keep)
        unused = tuple(b"blk.%d." % number for number in range(keep, blocks))

        # A part goes up to where the next one begins.
        starts = sorted({where for _, _, where in parts}) + [whole]
        size = {a: b - a for a, b in zip(starts, starts[1:], strict=False)}
        kept, table, place = [], b"", 0
        for name, shape, where in parts:
            if name.startswith(unused):
                continue
            table += _packed(name) + shape + struct.pack("<Q", place)
            kept.append((where, size[where]))
            place += (size[where] + step - 1) // step * step
        head = b"GGUF" + struct.pack("<IQQ", version, len(kept), len(facts))
        head += b"".join(
            _packed(name) + struct.pack("<I", kind) + value for name, (kind, value) in facts.items()
        )
        head += table
        with new.open("wb") as out:
            out.write(head + bytes(-len(head) % step))
            for where, length in kept:
                file.seek(begin + where)
                left = length
                while left:
                    data = file.read(min(PIECE, left))
                    if not data:
                        raise SystemExit(f"{old} is not complete. Download it again.")
                    out.write(data)
                    left -= len(data)
                out.write(bytes(-length % step))
    return tensors - len(kept)


def _text(value: bytes) -> bytes:
    return value[8:]


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    old, new = Path(sys.argv[1]), Path(sys.argv[2])
    left_out = clean(old, new)
    if left_out:
        print(f"{left_out} unused parts are out. Saved in {new}")
    else:
        print(f"Nothing to take out. Use {old}")


if __name__ == "__main__":
    main()
