"""Score a blind clip test: how many clips keep the meaning, and how good is a judge.

python scripts/score_clip_test.py CLIPS.json LABELS.json [ANSWER.txt ...]

CLIPS.json comes from make_clip_test.py and LABELS.json from its label.html: these are the answers
of a person, and they count as the truth. ANSWER.txt is what a judge answered to judge.txt. Any
model can be the judge, so two judges can be compared on the same cuts.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import judge

GOAL = 0.8


def read_judge(text: str) -> dict[str, bool]:
    """{place id: True when the judge says that the meaning changed}."""
    said = {}
    for item in judge.read_json(text)["places"]:
        if isinstance(item, dict) and isinstance(item.get("ok"), bool):
            said[str(item.get("id"))] = not item["ok"]
    return said


def clean_clips(clips: list[dict], bad: set[str], version: str) -> int:
    return sum(not bad.intersection(clip[version]["ids"]) for clip in clips)


def score(clips: list[dict], labels: dict[str, str], said: dict[str, bool] | None = None) -> dict:
    """Counts for the clips of a test. Places without a label or an answer are counted apart."""
    clips = [clip for clip in clips if "error" not in clip]
    places = {key for clip in clips for name in ("before", "after") for key in clip[name]["ids"]}
    bad = {key for key in places if labels.get(key) == "changed"}
    same = {key for key in places if labels.get(key) == "same"}
    found = {
        "clips": len(clips),
        "places": len(places),
        "no_label": len(places - set(labels)),
        "changed": len(bad),
        "clean_before": clean_clips(clips, bad, "before"),
        "clean_after": clean_clips(clips, bad, "after"),
        "longer": sum(clip["after"]["seconds"] for clip in clips)
        / max(1.0, sum(clip["before"]["seconds"] for clip in clips)),
    }
    if said is not None:
        caught = {key for key in bad if said.get(key)}
        found |= {
            "same": len(same),
            "caught": len(caught),
            "false_warnings": sum(bool(said.get(key)) for key in same),
            "no_answer": len(places - set(said)),
            # A place that the judge finds is repaired in the app before the video is made.
            "clean_with_judge": clean_clips(clips, bad - caught, "after"),
        }
    return found


def part(count: int, of: int) -> str:
    return f"{count} of {of} ({count / of:.0%})" if of else "none"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    def read(name: str) -> str:
        return Path(name).read_text(encoding="utf-8-sig")

    clips, labels = json.loads(read(sys.argv[1])), json.loads(read(sys.argv[2]))["answers"]
    base = score(clips, labels)
    total = base["clips"]
    print(f"{total} clips, {base['places']} cuts, {base['no_label']} without a label")
    print(f"Clean clips before the rules: {part(base['clean_before'], total)}")
    print(f"Clean clips after the rules:  {part(base['clean_after'], total)}, goal {GOAL:.0%}")
    print(f"Length after the rules: {base['longer']:.0%} of the length before")
    for name in sys.argv[3:]:
        done = score(clips, labels, read_judge(read(name)))
        print(f"\nJudge {Path(name).name}: {done['no_answer']} cuts without an answer")
        print(f"  Harmful cuts found: {part(done['caught'], done['changed'])}, goal {GOAL:.0%}")
        print(f"  False warnings: {part(done['false_warnings'], done['same'])}, goal under 20%")
        print(
            f"  Clean clips when every finding is repaired: {part(done['clean_with_judge'], total)}"
        )


if __name__ == "__main__":
    main()
