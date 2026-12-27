"""Find out who says each line in projects that were made before Relent did it by itself.

python scripts/find_speakers.py PROJECT_ID [PROJECT_ID ...]

The voice model runs on this computer. Stop Relent first, because both write to data/relent.db.
"""

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import voices
from core.projects import Store


def find(store: Store, project_id: str, show: int = 25) -> None:
    project = store.project(project_id)
    if not project:
        raise SystemExit(f"There is no project {project_id}.")
    lines = (project["result"] or {}).get("segments", [])
    if not lines or not project.get("video_path") or not Path(project["video_path"]).is_file():
        print(f"{project['name']}: the video or the transcript is missing.")
        return
    found = voices.in_video(project["video_path"], lines)

    def change(result: dict) -> None:
        for line, who in zip(result.get("segments", []), found, strict=False):
            line["speaker"] = who

    store.change_result(project_id, change)
    spoken: Counter = Counter()
    for line, who in zip(lines, found, strict=True):
        spoken["?" if who is None else f"Speaker {who + 1}"] += line["end"] - line["start"]
    print(f"\n{project['name']}")
    print(", ".join(f"{name}: {seconds:.0f} s" for name, seconds in sorted(spoken.items())))
    for number, (line, who) in enumerate(zip(lines[:show], found, strict=False), 1):
        print(f"{number:>4} {'?' if who is None else who + 1} {line['text']}")


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    store = Store(Path(__file__).resolve().parent.parent / "data" / "relent.db")
    for project_id in sys.argv[1:]:
        find(store, project_id)


if __name__ == "__main__":
    main()
