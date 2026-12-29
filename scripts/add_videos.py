"""Add every video of a folder to Relent, for the training or for the test. No clicks needed.

python scripts/add_videos.py train FOLDER
python scripts/add_videos.py test FOLDER

"test" also writes the videos to data/test_videos.json, so they never get into the training.
The videos stay in their folder, and Relent plays them from there: do not move them.
Stop the server of Relent first, because both need the graphics card. Ollama must run.
A video that is already in Relent is not added again, so a second run goes on after a stop.
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dotenv import load_dotenv

# Before the other imports, because they read the models from it.
load_dotenv(ROOT / ".env")

from make_training import (
    DATABASE,
    is_test_video,
    remember_test_video,
    saved_test_videos,
    sentences,
    test_texts,
)

import server
from core.finder import ROOM, tokens
from core.projects import Store

KINDS = ("train", "test")
PIECE = 1 << 20


def videos(folder: Path) -> list[Path]:
    known = {*server.VIDEO_MEDIA_TYPES, *server.AUDIO_ONLY_EXTS}
    return sorted(
        path.resolve()
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in known
    )


def _edges(path: Path) -> bytes:
    with path.open("rb") as file:
        begin = file.read(PIECE)
        file.seek(max(0, path.stat().st_size - PIECE))
        return begin + file.read(PIECE)


def same_file(path: Path, other: str | None) -> bool:
    """The same video, also when Relent has its own copy of it."""
    if not other or not Path(other).is_file():
        return False
    copy = Path(other)
    return copy.resolve() == path or (
        copy.stat().st_size == path.stat().st_size and _edges(copy) == _edges(path)
    )


def in_relent(store: Store, path: Path) -> str | None:
    """The id of the project with this video."""
    for row in store.projects():
        project = store.project(row["id"])
        if (project["result"] or {}).get("segments") and same_file(path, project["video_path"]):
            return row["id"]
    return None


def notes(kind: str, name: str, lines: list[dict], tests: dict[str, set[str]]) -> list[str]:
    """What the user should know about this video."""
    found = []
    others = {other: said for other, said in tests.items() if other != name}
    if is_test_video(name, lines, others):
        found.append(
            "it is also a test video, so it is not used for training"
            if kind == "train"
            else "it is the same as another test video"
        )
    if len(sentences(lines)) < 15:
        found.append("very little speech")
    if sum(tokens(line["text"]) + 12 for line in lines) > ROOM:
        found.append("long, so a local model cannot read it all at once")
    return found


def main() -> None:
    # A Windows console cannot print every title.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) != 3 or sys.argv[1] not in KINDS:
        raise SystemExit(__doc__)
    kind, folder = sys.argv[1], Path(sys.argv[2])
    if not folder.is_dir():
        raise SystemExit(f"There is no folder {folder}")
    found = videos(folder)
    if not found:
        raise SystemExit(f"There is no video in {folder}")
    store = Store(DATABASE)
    process = server._make_handlers(store, DATABASE.parent)["process"]
    failed = left_out = 0
    for number, path in enumerate(found, 1):
        shown, began = f"{number} of {len(found)} | {path.name}", time.time()
        name = in_relent(store, path)
        state = "already in Relent"
        if name and kind == "train" and name in saved_test_videos():
            left_out += 1
            print(f"{shown}: left out, it is one of the videos for the test", flush=True)
            continue
        if not name:
            print(f"{shown}: started", flush=True)
            job = {"id": "", "payload": {"source": str(path), "name": path.stem}}
            try:
                name = process(job, lambda *_: None)["project_id"]
            except Exception as exc:
                failed += 1
                print(f"{shown}: ERROR {type(exc).__name__}: {exc}", flush=True)
                continue
            state = f"added in {(time.time() - began) / 60:.1f} minutes"
        if kind == "test":
            remember_test_video(name)
        project = store.project(name)
        lines = project["result"]["segments"]
        length = lines[-1]["end"] / 60 if lines else 0
        more = "".join(f", {note}" for note in notes(kind, name, lines, test_texts()))
        print(
            f"{shown}: {state} | {name} | {project['name']} | {length:.0f} minutes,"
            f" {len(lines)} lines{more}",
            flush=True,
        )
    print(f"{len(found) - failed - left_out} of {len(found)} videos are ready for: {kind}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
