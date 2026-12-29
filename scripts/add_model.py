"""Put a model that you trained into Ollama on this computer.

python scripts/add_model.py MODEL.gguf [NAME] [BASE]

NAME is "relent-clip" when you leave it out, and BASE is "qwen3.5:4b": the model that it was made
from. It must be in Ollama, because its settings are used again. Ollama must run.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from clean_model import clean

from core.edges import TRAINED_PROMPT, Choice, lines_question
from core.llm import LLMError, Service, chat

ADDRESS = "http://localhost:11434/v1"
STORY = [
    "So that was the weather for today.",
    "Now I want to tell you how I lost my keys.",
    "I came home late and it was raining.",
    "I looked in every pocket, two times.",
    "Then my neighbour opened the door and laughed.",
    "The keys were still in the lock.",
    "Let us talk about the football match.",
]


def modelfile(base: str, model: Path) -> str:
    """The settings of the base model, with the new file in place of the old one."""
    lines = [line for line in base.splitlines() if not re.match(r"\s*(#|FROM\b|LICENSE\b)", line)]
    text = "\n".join(lines)
    # The licence is a long text between three quotes, and its first line is gone now.
    text = re.sub(r"^[^\n]*Apache License.*?\"\"\"\s*$", "", text, flags=re.DOTALL | re.MULTILINE)
    return f"FROM {json.dumps(model.resolve().as_posix())}\n{text.strip()}\n"


def ollama(*words: str) -> str:
    try:
        done = subprocess.run(
            ["ollama", *words], capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
    except FileNotFoundError:
        raise SystemExit("The command ollama was not found.") from None
    if done.returncode:
        raise SystemExit(f"ollama {words[0]} failed:\n{done.stderr.strip()[-1500:]}")
    return done.stdout


def add(name: str, base: str, model: Path) -> str:
    """Put the file in Ollama and ask one question. Returns the answer."""
    settings = model.with_name("Modelfile")
    settings.write_text(modelfile(ollama("show", "--modelfile", base), model), encoding="utf-8")
    ollama("create", name, "-f", str(settings))
    lines = [{"text": t, "start": n * 5.0, "end": n * 5.0 + 4.8} for n, t in enumerate(STORY)]
    choice = Choice(lines, [2, 3, 4], "how he lost his keys, 25 seconds", 25)
    try:
        return chat(
            TRAINED_PROMPT,
            lines_question(choice, "A test"),
            temperature=0,
            local_limit=200,
            service=Service(ADDRESS, "", name),
        )
    except LLMError as exc:
        raise SystemExit(f"{name} is in Ollama, but it gives no answer: {exc}") from exc


def main() -> None:
    model = Path(sys.argv[1])
    name = sys.argv[2] if len(sys.argv) > 2 else "relent-clip"
    base = sys.argv[3] if len(sys.argv) > 3 else "qwen3.5:4b"
    if not model.is_file():
        raise SystemExit(f"There is no file {model}")
    # A wrong base must not look like a problem of the new file.
    ollama("show", "--modelfile", base)
    try:
        said = add(name, base, model)
    except SystemExit as exc:
        smaller = model.with_name(f"{model.stem}-clean.gguf")
        if not clean(model, smaller):
            raise
        print(f"{exc}\nNow without the unused block of the model:", flush=True)
        said = add(name, base, smaller)
    print(f"{name} says: {said}")
    print('A good answer is {"first": 2, "last": 6}. Then test it with scripts/edges_test.py.')


if __name__ == "__main__":
    main()
