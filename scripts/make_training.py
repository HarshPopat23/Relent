"""Make training examples for a small model that chooses the first and the last line of a clip.

python scripts/make_training.py [labels_train.json ...]

The examples come from this computer only:
- labels_train.json: clips that you corrected on the page of scripts/label_clips.py
- your choices in the app: a version that you picked, or lines that you moved, and then applied
- short videos that a person cut from a long one, when both are projects in Relent

Test videos never go in, or the test would mean nothing. Clips that Claude chose or repaired do not
go in either: the terms of Anthropic limit what its answers may train.
Writes train.jsonl, val.jsonl and report.txt to data/training, with the files for the training. No AI model is used.
"""

import json
import random
import re
import shutil
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.edges import LONGEST, SHORTEST, TRAINED_PROMPT, Choice, lines_question
from core.projects import Store
from core.script_generator import _parse_target_seconds

DATABASE = ROOT / "data" / "relent.db"
OUTPUT = ROOT / "data" / "training"
# The projects that scripts/add_videos.py added only for the test.
TEST_VIDEOS = ROOT / "data" / "test_videos.json"
# So many questions are made from one clip. The model must find it from different places.
VARIANTS = 4
# One video of so many is only for checking, never for learning.
CHECK_ONE_OF = 7
SHORT_VIDEO = 180
# Share of the words of a short video that must be in one place of the long one.
SAME_WORDS = 0.8
MOST_EXTRA = 1.15


def saved_test_videos() -> list[str]:
    if not TEST_VIDEOS.is_file():
        return []
    return json.loads(TEST_VIDEOS.read_text(encoding="utf-8"))


def remember_test_video(name: str) -> None:
    names = saved_test_videos()
    if name not in names:
        TEST_VIDEOS.parent.mkdir(parents=True, exist_ok=True)
        TEST_VIDEOS.write_text(json.dumps([*names, name], indent=1), encoding="utf-8")


def test_texts(folder: Path = ROOT) -> dict[str, set[str]]:
    """{project id: its long sentences} of every video for a test."""
    names = set(saved_test_videos())
    for path in folder.glob("review_*/tests.json"):
        names |= {test["project"] for test in json.loads(path.read_text(encoding="utf-8-sig"))}
    for path in folder.glob("review_*/label_plan.json"):
        names |= {test["project"] for test in json.loads(path.read_text(encoding="utf-8-sig"))}
    store = Store(DATABASE)
    projects = {name: store.project(name) for name in names}
    return {
        name: sentences(((project or {}).get("result") or {}).get("segments") or [])
        for name, project in projects.items()
    }


def sentences(lines: list[dict]) -> set[str]:
    texts = [" ".join(_words(line["text"])) for line in lines]
    return {text for text in texts if len(text.split()) >= 5}


def is_test_video(name: str, lines: list[dict], texts: dict[str, set[str]]) -> bool:
    """The test video itself, or the same video that was added a second time."""
    mine = sentences(lines)
    return name in texts or any(
        len(mine & other) >= 0.2 * min(len(mine), len(other))
        for other in texts.values()
        if other and mine
    )


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower().replace("’", "'"))


def from_choices(store: Store) -> list[dict]:
    """Clips that the user applied after a real choice."""
    found = []
    for choice in store.choices():
        said = choice["details"]
        lines = said["lines"]
        picked = said["versions"][said["picked"]]
        # The first version without any change can also mean that nobody looked at it.
        if not said["applied"] or not (said["moved"] or said["picked"]):
            continue
        # Older choices have no "undone", so nobody knows if the user kept that clip.
        if said.get("undone", True):
            continue
        if picked["by"] == "chat" or said["repaired"]:
            continue
        if not lines or lines != list(range(lines[0], lines[-1] + 1)):
            continue
        found.append(
            {
                "project": choice["project_id"],
                "request": choice["request"],
                "first": lines[0] + 1,
                "last": lines[-1] + 1,
                "source": "app",
            }
        )
    return found


def find_inside(short: list[dict], long: list[dict]) -> tuple[int, int] | None:
    """The lines of the long video that the short one was cut from, counted from 1."""
    words = [word for line in short for word in _words(line["text"])]
    where, all_words = [], []
    for number, line in enumerate(long):
        for word in _words(line["text"]):
            all_words.append(word)
            where.append(number)
    if len(words) < 25 or len(all_words) < 3 * len(words):
        return None
    blocks = [
        block
        for block in SequenceMatcher(None, words, all_words, autojunk=False).get_matching_blocks()
        if block.size >= 4
    ]
    if not blocks:
        return None
    first, last = blocks[0].b, blocks[-1].b + blocks[-1].size
    if sum(block.size for block in blocks) < SAME_WORDS * len(words):
        return None
    if last - first > MOST_EXTRA * len(words):
        return None  # It was made from more than one place.
    inside = Counter(where[first:last])
    sizes = Counter(where)
    lines = [number for number, count in inside.items() if count >= 0.5 * sizes[number]]
    return (min(lines) + 1, max(lines) + 1) if lines else None


def from_short_videos(projects: list[dict]) -> list[dict]:
    """A person chose the start and the end of a short video, so they are good examples."""
    found = []
    for short in projects:
        lines = short["result"]["segments"]
        if not lines or lines[-1]["end"] - lines[0]["start"] > SHORT_VIDEO:
            continue
        for long in projects:
            if long["result"]["segments"][-1]["end"] < 3 * lines[-1]["end"]:
                continue
            piece = find_inside(lines, long["result"]["segments"])
            if piece:
                title = re.sub(r"#\w+|\|.*$", "", short["name"]).strip()
                length = lines[-1]["end"] - lines[0]["start"]
                found.append(
                    {
                        "project": long["id"],
                        "request": f"{title}, {_asked(length)}",
                        "first": piece[0],
                        "last": piece[1],
                        "source": "short video",
                    }
                )
                break
    return found


def _asked(length: float) -> str:
    for seconds, words in ((30, "30 seconds"), (60, "1 minute")):
        if seconds * SHORTEST <= length <= seconds * LONGEST:
            return words
    return f"{round(length / 10) * 10} seconds"


def questions(lines: list[dict], clip: dict, title: str) -> tuple[list[dict], str]:
    """(training messages for one clip, why there are none)."""
    first, last = clip["first"] - 1, clip["last"] - 1
    seconds = _parse_target_seconds(clip["request"])
    if not 0 <= first <= last < len(lines) or not seconds:
        return [], "the lines or the length are missing"
    length = lines[last]["end"] - lines[first]["start"]
    if not seconds * SHORTEST <= length <= seconds * LONGEST:
        return [], "the clip is too long or too short for its request"
    dice = random.Random(f"{clip['project']}|{clip['request']}|{first}|{last}")
    made, seen = [], set()
    # The search in the app rarely starts at the right line, so the model learns from such places.
    for turn in range(VARIANTS * 5):
        if len(made) == VARIANTS:
            break
        low = max(0, first + (dice.randint(-6, 4) if turn else 0))
        high = min(len(lines) - 1, last + (dice.randint(-4, 6) if turn else 0))
        if high < low or (low, high) in seen or high < first or low > last:
            continue
        seen.add((low, high))
        choice = Choice(lines, list(range(low, high + 1)), clip["request"], seconds)
        if (first, last) not in choice.pieces:
            if turn == 0:
                return [], "the rules of the app do not start or stop there"
            continue
        answer = json.dumps({"first": first + 1, "last": last + 1})
        made.append(
            {
                "messages": [
                    {"role": "system", "content": TRAINED_PROMPT},
                    {"role": "user", "content": lines_question(choice, title)},
                    {"role": "assistant", "content": answer},
                ],
                "video": clip["project"],
                "source": clip["source"],
            }
        )
    return made, ""


def split(names: list[str]) -> set[str]:
    """The videos for checking. The same ones every time, when only a few videos are new."""
    order = sorted(names, key=lambda name: random.Random(name).random())
    return set(order[: max(1, len(names) // CHECK_ONE_OF)]) if len(names) > 1 else set()


def build(clips: list[dict], projects: dict[str, dict], tests: dict[str, set[str]]) -> tuple:
    """(learning examples, checking examples, a text about them)."""
    left_out: Counter = Counter()
    good: dict[str, list[dict]] = {}
    used: Counter = Counter()
    seen = set()
    for clip in clips:
        project = projects.get(clip["project"])
        if not project:
            left_out["the project is gone"] += 1
            continue
        lines = project["result"]["segments"]
        if is_test_video(clip["project"], lines, tests):
            left_out["a test video"] += 1
            continue
        key = clip["project"], clip["request"].lower(), clip["first"], clip["last"]
        if key in seen:
            continue
        seen.add(key)
        made, why = questions(lines, clip, project["name"])
        if why:
            left_out[why] += 1
            continue
        used[clip["source"]] += 1
        good.setdefault(clip["project"], []).extend(made)
    check = split(sorted(good))
    train = [example for name, made in good.items() if name not in check for example in made]
    # Once per clip is enough for checking.
    val = []
    for name in sorted(check):
        answers = set()
        for example in good[name]:
            key = example["messages"][1]["content"].split("\nLines:")[0]
            if key not in answers:
                answers.add(key)
                val.append(example)
    random.Random(1).shuffle(train)
    report = [
        f"good clips: {sum(used.values())} from {len(good)} videos",
        *(f"  {source}: {count}" for source, count in used.items()),
        f"left out: {sum(left_out.values())}",
        *(f"  {why}: {count}" for why, count in left_out.items()),
        f"train.jsonl: {len(train)} questions from {len(good) - len(check)} videos",
        f"val.jsonl: {len(val)} questions from {len(check)} other videos",
    ]
    if sum(used.values()) < 300:
        report.append(
            "This is enough for a trial, but not for a good model. Aim for 300 good clips."
        )
    return train, val, "\n".join(report)


def main() -> None:
    # A Windows console cannot print every title.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    store = Store(DATABASE)
    everything = [store.project(row["id"]) for row in store.projects()]
    projects = {
        project["id"]: project
        for project in everything
        if ((project or {}).get("result") or {}).get("segments")
    }
    clips = []
    for name in sys.argv[1:]:
        said = json.loads(Path(name).read_text(encoding="utf-8-sig"))
        clips += [{**clip, "source": "page"} for clip in said]
    clips += from_choices(store) + from_short_videos(list(projects.values()))
    tests = test_texts()
    if not tests:
        raise SystemExit("There is no review_*/tests.json, so test videos cannot be left out.")
    train, val, report = build(clips, projects, tests)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, examples in (("train.jsonl", train), ("val.jsonl", val)):
        text = "".join(json.dumps(example, ensure_ascii=False) + "\n" for example in examples)
        (OUTPUT / name).write_text(text, encoding="utf-8")
    (OUTPUT / "report.txt").write_text(report + "\n", encoding="utf-8")
    # Everything for Colab or the lab is then in one folder.
    for name in ("train.py", "relent_training.ipynb"):
        shutil.copy(ROOT / "training" / name, OUTPUT / name)
    print(report)
    print(f"Saved in {OUTPUT}")


if __name__ == "__main__":
    main()
