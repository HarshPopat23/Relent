"""Edits, undo, review, export and jobs."""

import json
import random
import threading
import time
from fractions import Fraction
from xml.etree import ElementTree as ET

import pytest

import core.edit_chat as edit_chat
from core.projects import JobRunner, StaleEdit, Store
from core.review import (
    apply_accepted,
    heard,
    line_range,
    make_clip_proposal,
    make_proposal,
    move_edges,
)
from core.timeline import (
    EditError,
    apply_op,
    new_timeline,
    output_captions,
    split_caption,
    total_frames,
)
from core.timeline_export import file_url, to_srt, to_xml
from utils.ffmpeg import media_info, run_ffmpeg

LINES = [
    {"start": 0.5, "end": 3.0, "text": "Exercise is good for you."},
    {"start": 3.2, "end": 6.0, "text": "But it will not make you lose weight on its own."},
    {"start": 6.4, "end": 9.0, "text": "Sleep matters too."},
    {"start": 9.5, "end": 12.0, "text": "However, few people sleep enough."},
    {"start": 12.3, "end": 15.0, "text": "That is the end."},
]
MEDIA = {"path": "D:\\My videos\\a & b #1.mp4", "width": 1920, "height": 1080, "channels": 2}


@pytest.fixture
def timeline():
    return new_timeline(Fraction(30), 16)


def spans(timeline):
    return [(clip["in"], clip["out"]) for clip in timeline["clips"]]


def test_split_trim_move_and_delete(timeline):
    edit = apply_op(timeline, {"type": "split", "clip": 1, "at": 100})
    assert spans(edit) == [(0, 100), (100, 480)] and spans(timeline) == [(0, 480)]
    edit = apply_op(edit, {"type": "trim", "clip": 2, "in": 130})
    edit = apply_op(edit, {"type": "move", "clip": 2, "to": 0})
    assert spans(edit) == [(130, 480), (0, 100)]
    edit = apply_op(edit, {"type": "delete", "clip": 1})
    assert spans(edit) == [(130, 480)]


@pytest.mark.parametrize(
    "op",
    [
        {"type": "delete", "clip": 1},
        {"type": "delete", "clip": 9},
        {"type": "split", "clip": 1, "at": 3},
        {"type": "trim", "clip": 1, "in": 475},
        {"type": "trim", "clip": 1, "out": 481},
        {"type": "remove", "in": 0, "out": 480},
        {"type": "remove", "in": 5.5, "out": 9},
        {"type": "set", "shape": "circle"},
        {"type": "set", "crop_x": 2},
        {"type": "explode"},
        None,
    ],
)
def test_impossible_edits_are_refused(timeline, op):
    with pytest.raises(EditError):
        apply_op(timeline, op)


def test_remove_then_add_restores_one_piece(timeline):
    cut = apply_op(timeline, {"type": "remove", "in": 100, "out": 200})
    assert spans(cut) == [(0, 100), (200, 480)]
    back = apply_op(cut, {"type": "add", "in": 100, "out": 200})
    assert total_frames(back) == 480


def test_random_edits_stay_valid(timeline):
    random.seed(1)
    done = 0
    for _ in range(4000):
        clip = random.choice(timeline["clips"])
        a, b = sorted(random.sample(range(481), 2))
        op = random.choice(
            [
                {"type": "split", "clip": clip["id"], "at": a},
                {"type": "trim", "clip": clip["id"], "in": a, "out": b},
                {"type": "remove", "in": a, "out": min(b, a + 60)},
                {"type": "add", "in": a, "out": b},
                {"type": "move", "clip": clip["id"], "to": random.randrange(8)},
            ]
        )
        try:
            changed = apply_op(timeline, op)
        except EditError:
            continue
        done += 1
        ids = [item["id"] for item in changed["clips"]]
        assert len(ids) == len(set(ids)) and changed["next_id"] > max(ids)
        assert all(
            0 <= first and last - first >= 12 and last <= 480 for first, last in spans(changed)
        )
        if op["type"] == "remove":
            assert all(last <= op["in"] or first >= op["out"] for first, last in spans(changed))
        timeline = changed
    assert done > 1000


def test_captions_follow_the_edit(timeline):
    edit = apply_op(timeline, {"type": "remove", "in": 0, "out": 186})
    cues = output_captions(edit, LINES)
    assert cues[0]["text"] == "Sleep matters too." and cues[0]["start"] == pytest.approx(0.2)
    assert to_srt(edit, LINES).startswith("1\n00:00:00,200 --> 00:00:02,800\nSleep matters too.")


def test_undo_redo_and_versions_survive_a_restart(tmp_path, timeline):
    store = Store(tmp_path / "relent.db")
    project = store.create_project("Talk", "a.mp4", {"title": "Talk"}, timeline)
    cut = apply_op(timeline, {"type": "remove", "in": 0, "out": 90})
    assert store.commit(project, 0, cut, "Cut line 1", "you") == 1
    store.save_version(project, "Short", cut)

    store = Store(tmp_path / "relent.db")
    assert store.step(project, undo=True) == "Cut line 1"
    assert store.project(project)["timeline"] == timeline
    assert store.step(project, undo=True) is None
    assert store.step(project, undo=False) == "Cut line 1"
    assert store.project(project)["timeline"] == cut
    version = store.versions(project)[0]
    assert store.version(project, version["id"]) == cut
    assert store.version("someone else", version["id"]) is None


def test_a_new_edit_clears_redo_and_a_stale_edit_is_refused(tmp_path, timeline):
    store = Store(tmp_path / "relent.db")
    project = store.create_project("Talk", None, {}, timeline)
    cut = apply_op(timeline, {"type": "remove", "in": 0, "out": 90})
    store.commit(project, 0, cut, "one", "you")
    with pytest.raises(StaleEdit):
        store.commit(project, 0, timeline, "late", "ai")
    store.step(project, undo=True)
    store.commit(project, 2, cut, "two", "you")
    assert store.step(project, undo=False) is None
    assert store.delete_project(project) and store.history(project) == []


def wait_for(store, job, *states):
    for _ in range(200):
        if store.job(job)["status"] in states:
            return store.job(job)
        time.sleep(0.02)
    raise AssertionError(store.job(job))


def test_jobs_run_fail_cancel_and_recover(tmp_path):
    store, go = Store(tmp_path / "relent.db"), threading.Event()

    def slow(job, report):
        report("Working", 0.5)
        go.wait(5)
        report("Still working", 0.7)

    def broken(job, report):
        raise RuntimeError("No sound in this video.")

    runner = JobRunner(
        store, {"ok": lambda job, report: job["payload"], "slow": slow, "bad": broken}
    )
    assert wait_for(store, runner.start("ok", {"a": 1}), "done")["result"] == {"a": 1}
    assert wait_for(store, runner.start("bad", {}), "failed")["error"] == "No sound in this video."
    first, second = runner.start("slow", {}), runner.start("ok", {})
    assert wait_for(store, first, "running")
    assert runner.cancel(second) and runner.cancel(first)
    go.set()
    assert wait_for(store, first, "cancelled") and store.job(second)["status"] == "cancelled"

    store._write("UPDATE jobs SET status = 'running' WHERE id = ?", (first,))
    JobRunner(store, {})
    assert "closed" in store.job(first)["error"]


def test_review_accepts_single_changes_and_warns(timeline):
    edits = [
        {"op": {"type": "remove", **line_range(timeline, LINES, 1, 1)}, "label": "Cut line 2"},
        {"op": {"type": "remove", **line_range(timeline, LINES, 4, 4)}, "label": "Cut line 5"},
        {"op": {"type": "delete", "clip": 77}, "label": "Cut nothing"},
    ]
    proposal = make_proposal(timeline, 0, LINES, edits, "Shorter")
    first, second = proposal["changes"]
    assert first["removed"] == [1] and "may change the meaning" in first["warnings"][0]
    assert second["removed"] == [4] and not second["warnings"]
    assert len(proposal["problems"]) == 1
    first["accepted"] = False
    result, failed = apply_accepted(timeline, proposal)
    assert heard(result, LINES) == [0, 1, 2, 3] and not failed


def edit(action, first=0, last=0):
    numbers = {"first": first, "last": last, "piece": 0, "position": 0}
    return {"action": action, **numbers, "reason": "because"}


def fake_chat(monkeypatch, plan, find=None):
    """Answer each request with the edits or ranges for it. Returns the list of what was asked."""
    asked = []

    def chat(system, user, **options):
        asked.append({"system": system, "user": user, **options})
        if "ranges" in options["json_schema"]["properties"]:
            return json.dumps({"ranges": find(user) if find else []})
        return plan if isinstance(plan, str) else json.dumps({"edits": plan, "reply": "Done"})

    monkeypatch.setattr(edit_chat, "chat", chat)
    return asked


def without_topic_search(monkeypatch):
    """Test the general plan, which also handles requests that are not about one topic."""
    monkeypatch.setattr(edit_chat, "_plan_topic", lambda *args: None)


def test_chat_edits_use_only_real_lines(monkeypatch, timeline):
    without_topic_search(monkeypatch)
    fake_chat(monkeypatch, [edit("remove_lines", 3, 4), edit("remove_lines", 4, 90)])
    request = "cut the part about sleep and add captions"
    edits, reply, refused = edit_chat.plan_edits(request, timeline, LINES)
    assert [item["label"] for item in edits] == ["Cut lines 3 to 4", "Turn captions on"]
    assert reply == "Done" and len(refused) == 1
    result, _ = apply_accepted(timeline, make_proposal(timeline, 0, LINES, edits, "x"))
    assert heard(result, LINES) == [0, 1, 4] and result["captions"]

    fake_chat(monkeypatch, [edit("keep_only_lines", 5, 5), edit("keep_only_lines", 1, 2)])
    edits, _, _ = edit_chat.plan_edits("keep the start and the end", timeline, LINES)
    result, _ = apply_accepted(timeline, make_proposal(timeline, 0, LINES, edits, "x"))
    assert heard(result, LINES) == [0, 1, 4]


def test_the_model_can_only_do_what_the_words_ask_for(monkeypatch, timeline):
    without_topic_search(monkeypatch)
    asked = fake_chat(
        monkeypatch,
        [edit("add_lines", 1, 2), edit("remove_lines", 1, 2), edit("keep_only_lines", 3, 4)],
    )
    cases = {
        "Bring back the part about his mother": ["Bring back lines 1 to 2"],
        "Bring back the part that you cut": ["Bring back lines 1 to 2"],
        "Cut the greeting at the start": ["Cut lines 1 to 2"],
        "Cut the part where they get back to school": ["Cut lines 1 to 2"],
        "Keep only the opening": ["Keep only 1 part"],
    }
    for request, labels in cases.items():
        edits, _, refused = edit_chat.plan_edits(request, timeline, LINES)
        assert [item["label"] for item in edits] == labels and len(refused) == 2
    assert "remove_lines" not in asked[0]["system"]


@pytest.mark.parametrize(
    ("request_text", "settings"),
    [
        ("Add captions", {"captions": True}),
        ("Turn off the subtitles", None),
        ("Remove the captions", {"captions": False}),
        (
            "Make it vertical for Instagram and add captions",
            {"captions": True, "shape": "vertical"},
        ),
        ("Make a square video for Instagram", {"shape": "square"}),
        ("Back to 16:9", {"shape": "source"}),
    ],
)
def test_captions_and_shape_need_no_model(monkeypatch, timeline, request_text, settings):
    monkeypatch.setattr(edit_chat, "chat", lambda *a, **k: pytest.fail("the model was asked"))
    settings = settings or {"captions": False}
    edits, _, refused = edit_chat.plan_edits(request_text, timeline, LINES)
    done = {key: value for item in edits for key, value in item["op"].items() if key != "type"}
    assert done == settings and not refused


def test_impossible_requests_say_so(monkeypatch, timeline):
    monkeypatch.setattr(edit_chat, "chat", lambda *a, **k: pytest.fail("the model was asked"))
    edits, reply, _ = edit_chat.plan_edits("Add happy music", timeline, LINES)
    assert not edits and "cannot add music" in reply
    edits, _, refused = edit_chat.plan_edits("Make it vertical and add music", timeline, LINES)
    assert len(edits) == 1 and "cannot add music" in refused[0]


def test_an_unreadable_answer_is_asked_once_more(monkeypatch, timeline):
    without_topic_search(monkeypatch)
    asked = fake_chat(monkeypatch, '{"edits": [{"action": "remo')
    with pytest.raises(edit_chat.LLMError, match="unreadable"):
        edit_chat.plan_edits("cut the part about sleep", timeline, LINES)
    assert [item["temperature"] for item in asked] == [0, 0.4]
    assert all(item["local_limit"] for item in asked)


def test_long_transcripts_are_read_completely(monkeypatch):
    without_topic_search(monkeypatch)
    lines = [
        {"start": i, "end": i + 1, "text": f"Sentence {i} about nothing at all."}
        for i in range(900)
    ]
    lines[700]["text"] = "She woke me up early."
    seen = set()

    def find(user):
        numbers = {int(row.split()[0]) for row in user.split("\n") if row[:1].isdigit()}
        seen.update(numbers)
        return [{"first": 700, "last": 702}] if {700, 702} <= numbers else []

    monkeypatch.setattr(edit_chat, "_is_local", lambda: True)
    long = new_timeline(Fraction(30), 900)
    asked = fake_chat(monkeypatch, [edit("remove_lines", 700, 702)], find)
    edits, _, refused = edit_chat.plan_edits("cut the story about his mother", long, lines)
    assert [item["label"] for item in edits] == ["Cut lines 700 to 702"] and not refused
    assert seen == set(range(1, 901))
    final = asked[-1]["user"]
    # The opening and the ending are always there, and gaps are named.
    assert "\n1 + " in final and "\n900 + " in final and "are not shown)" in final
    assert max(len(item["user"]) for item in asked) < 9500


def test_xml_describes_the_edit(timeline):
    edit = apply_op(timeline, {"type": "remove", "in": 100, "out": 200})
    edit = apply_op(edit, {"type": "move", "clip": 2, "to": 0})
    root = ET.fromstring(to_xml("A & B", edit, MEDIA))
    items = root.findall(".//video/track/clipitem")
    assert [[int(i.findtext(t)) for t in ("start", "end", "in", "out")] for i in items] == [
        [0, 280, 200, 480],
        [280, 380, 0, 100],
    ]
    assert len(root.findall(".//audio/track")) == 2
    assert root.findtext(".//pathurl") == "file://localhost/D%3a/My%20videos/a%20%26%20b%20%231.mp4"
    assert file_url("/home/x/v.mp4") == "file://localhost/home/x/v.mp4"
    silent = ET.fromstring(to_xml("Quiet", edit, {**MEDIA, "channels": 0}))
    assert silent.find(".//sequence/media/audio") is None


def test_a_chosen_clip_is_reviewed_by_passage(timeline):
    parts = [(0.35, 3.1), (6.2, 9.2), (12.2, 15.1)]
    proposal = make_clip_proposal(timeline, 0, LINES, parts, "Clip", ["Opening", "Sleep", "End"])
    first, second, third = proposal["changes"]
    assert "may change the meaning" in first["warnings"][0] and first["added"] == [0]
    assert "However" in second["warnings"][0] and not third["warnings"]
    second["accepted"] = False
    result, failed = apply_accepted(timeline, proposal)
    assert heard(result, LINES) == [0, 4] and not failed
    for change in proposal["changes"]:
        change["accepted"] = False
    assert apply_accepted(timeline, proposal) == (timeline, [])


def test_the_chat_is_told_what_can_be_seen(monkeypatch, timeline):
    asked = []

    def chat(system, user, **options):
        asked.append(user)
        return json.dumps({"edits": [], "reply": "Nothing fits."})

    monkeypatch.setattr(edit_chat, "chat", chat)
    seen = [{"start": 6, "end": 13, "shot": "slide or screen", "description": "A sleep chart."}]
    assert edit_chat.plan_edits("cut the slide", timeline, LINES, seen) == ([], "Nothing fits.", [])
    assert "Lines 3-5: slide or screen. A sleep chart." in asked[0]


def test_media_info_reads_size_length_and_sound(tmp_path):
    video, silent = tmp_path / "v.mp4", tmp_path / "s.mp4"
    picture = ["-f", "lavfi", "-i", "testsrc=s=320x180:r=25:d=2"]
    sound = ["-f", "lavfi", "-i", "sine=d=2"]
    run_ffmpeg([*picture, *sound, "-pix_fmt", "yuv420p", str(video)], "x")
    run_ffmpeg([*picture, "-pix_fmt", "yuv420p", str(silent)], "x")
    info = media_info(str(video))
    assert info["seconds"] == pytest.approx(2, abs=0.1)
    assert (info["width"], info["height"], info["channels"]) == (320, 180, 1)
    assert media_info(str(silent))["channels"] == 0


def test_a_sentence_that_the_next_passage_keeps_gives_no_warning(timeline):
    parts = [(0.35, 3.1), (3.1, 6.1), (12.2, 15.1)]
    first, second, _ = make_clip_proposal(timeline, 0, LINES, parts, "Clip")["changes"]
    assert not first["warnings"] and not second["warnings"]


def test_an_edit_that_leaves_no_speech_is_refused(timeline):
    everything = line_range(timeline, LINES, 0, 4)
    assert everything["out"] < timeline["length"]
    edits = [{"op": {"type": "remove", **everything}, "label": "Cut lines 1 to 5"}]
    proposal = make_proposal(timeline, 0, LINES, edits, "Delete everything")
    assert not proposal["changes"] and "no speech" in proposal["problems"][0]


def test_names_that_nobody_said_change_nothing(monkeypatch, timeline):
    without_topic_search(monkeypatch)
    asked = fake_chat(monkeypatch, [edit("remove_lines", 1, 2)])
    lines = [*LINES[:2], {**LINES[2], "text": "Jasmine and Michael Jordan sleep."}, *LINES[3:]]
    plan = edit_chat.plan_edits
    edits, reply, _ = plan("Cut the stories about Andoni and Shantell.", timeline, lines)
    assert not edits and "Andoni or Shantell" in reply and not asked
    assert plan("Cut the story about Jazmin.", timeline, lines)[0]
    assert plan("Cut the part where Obama tells about home", timeline, lines, video="Obama talk")[0]
    assert plan("Cut the greeting on Monday", timeline, lines)[0]


def test_lines_the_model_asks_for_are_shown_once(monkeypatch):
    without_topic_search(monkeypatch)
    lines = [
        {"start": i, "end": i + 1, "text": f"Sentence {i} about nothing at all."}
        for i in range(900)
    ]
    long = new_timeline(Fraction(30), 900)
    monkeypatch.setattr(edit_chat, "_is_local", lambda: True)
    asked = fake_chat(monkeypatch, [edit("keep_only_lines", 400, 410)])
    edits, _, refused = edit_chat.plan_edits("keep only the middle", long, lines)
    assert [item["label"] for item in edits] == ["Keep only 1 part"] and not refused
    plans = [item for item in asked if "edits" in item["json_schema"]["properties"]]
    assert len(plans) == 2 and "\n405 + " in plans[1]["user"] and "\n405 + " not in plans[0]["user"]


STORY = [
    "Hello everyone, how is everybody doing today?",
    "I am here with students from Virginia.",
    "I know that for many of you, today is the first day of school.",
    "Some of you are still wishing it were summer.",
    "I know that feeling well.",
    "My mother taught me extra lessons herself.",
    "She woke me up at 4:30 in the morning.",
    "I was not happy about getting up that early.",
    "She said this is no picnic for me either.",
    "So now let me talk about school.",
    "Every one of you is good at something.",
    "You need education to find out what it is.",
    "You could write a great paper one day.",
    "You could invent the next medicine.",
    "Do not give up on yourself, whatever happens.",
    "When you give up on yourself, you give up on your country.",
    "I want you to wash your hands a lot.",
    "Stay home when you do not feel well.",
    "Work hard and make us all proud.",
    "Thank you and God bless America.",
]


def topic_model(monkeypatch, word_scores, about=True):
    """A model that scores a passage by the words in it, and marks the lines with those words."""
    from core import script_generator

    lines = [
        {"start": i * 6.0, "end": i * 6 + 5.5, "text": text, "line": i}
        for i, text in enumerate(STORY)
    ]
    parts = [range(i, min(i + 4, 20)) for i in range(0, 20, 4)]
    monkeypatch.setattr(script_generator, "split_passages", lambda area: parts[: len(area) // 4])
    monkeypatch.setattr(edit_chat, "split_passages", lambda area: parts)

    def score(texts, request, title):
        return {
            i: max((s for word, s in word_scores.items() if word in text), default=1)
            for i, text in enumerate(texts)
        }

    def mark(segments, near, request, target):
        wanted = [i for i in near if any(word in segments[i]["text"] for word in word_scores)]
        return set(wanted), set()

    monkeypatch.setattr(script_generator, "_score_batch", score)
    monkeypatch.setattr(script_generator, "_mark_lines", mark)
    fake = {"about_the_topic": about}
    monkeypatch.setattr(edit_chat, "chat", lambda *args, **kwargs: json.dumps(fake))
    return new_timeline(Fraction(30), 120), lines


def test_a_topic_is_found_like_a_clip(monkeypatch):
    long, lines = topic_model(monkeypatch, {"mother": 9, "4:30": 9, "picnic": 9})
    edits, reply, refused = edit_chat.plan_edits("Cut the part about his mother.", long, lines)
    # One line between marked lines belongs to the story, although nobody marked it.
    assert [item["label"] for item in edits] == ["Cut lines 6 to 9"] and not reply and not refused
    result, _ = apply_accepted(long, make_proposal(long, 0, lines, edits, "x"))
    assert heard(result, lines) == [0, 1, 2, 3, 4, *range(9, 20)]
    back, _, _ = edit_chat.plan_edits("Bring back the part about his mother", result, lines)
    result, _ = apply_accepted(result, make_proposal(result, 0, lines, back, "x"))
    assert heard(result, lines) == list(range(20))
    only, _, _ = edit_chat.plan_edits(
        "Keep only the part about his mother and add captions", long, lines
    )
    result, _ = apply_accepted(long, make_proposal(long, 0, lines, only, "x"))
    assert heard(result, lines) == [5, 6, 7, 8] and result["captions"]


def test_a_topic_that_is_not_there_changes_nothing(monkeypatch):
    long, lines = topic_model(monkeypatch, {"mother": 5})
    edits, reply, _ = edit_chat.plan_edits("Cut the part about the weather", long, lines)
    assert not edits and "found no part about \u201cthe weather\u201d" in reply
    # High scores are checked once more against the words themselves.
    long, lines = topic_model(monkeypatch, {"mother": 9}, about=False)
    edits, reply, _ = edit_chat.plan_edits("Cut the part about the weather", long, lines)
    assert not edits and "found no part" in reply


def test_a_topic_that_is_everywhere_is_not_cut(monkeypatch):
    long, lines = topic_model(monkeypatch, {"o": 9})
    edits, reply, _ = edit_chat.plan_edits("Cut the part about school life", long, lines)
    assert not edits and "more exactly" in reply


def test_low_scores_need_the_same_words(monkeypatch):
    long, lines = topic_model(monkeypatch, {"mother": 5, "4:30": 5, "country": 5})
    edits, _, _ = edit_chat.plan_edits("Cut the part about his mother", long, lines)
    # Lines 5 to 8 are the passage. The passage about the country has the same score.
    # A low score is only an offer. Nothing is chosen for the user.
    assert [item["label"] for item in edits] == ["Maybe: cut lines 6 to 7"]
    proposal = make_proposal(long, 0, lines, edits, "x")
    assert [change["accepted"] for change in proposal["changes"]] == [False]
    assert apply_accepted(long, proposal)[0] == long
    assert proposal["frames_after"] == proposal["frames_before"]

    from core import script_generator

    monkeypatch.setattr(script_generator, "_score_batch", lambda *args: {})
    edits, reply, _ = edit_chat.plan_edits("Cut the part about his mother", long, lines)
    assert not edits and "did not read the whole video" in reply


def test_places_need_no_model(monkeypatch):
    long, lines = topic_model(monkeypatch, {})
    monkeypatch.setattr(edit_chat, "chat", lambda *args, **kwargs: pytest.fail("asked the model"))
    edits, _, _ = edit_chat.plan_edits("Keep only the opening and the ending.", long, lines)
    result, _ = apply_accepted(long, make_proposal(long, 0, lines, edits, "x"))
    assert heard(result, lines) == [0, 1, 2, 3, 16, 17, 18, 19]
    edits, _, _ = edit_chat.plan_edits("Cut the intro", long, lines)
    assert [item["label"] for item in edits] == ["Cut lines 1 to 4"]


@pytest.mark.parametrize(
    "request_text",
    [
        "Keep everything except the part about his mother",
        "Cut the first 10 seconds",
        "Bring back what you cut",
        "Cut line 4",
        "Keep only the middle",
        "Don't cut the part about his mother",
        "Remove everything",
        "Cut the slide about money",
        "Cut the long pauses",
    ],
)
def test_other_requests_are_not_read_as_a_topic(monkeypatch, timeline, request_text):
    monkeypatch.setattr(edit_chat, "find_topic", lambda *args: pytest.fail("searched a topic"))
    fake_chat(monkeypatch, [])
    edit_chat.plan_edits(request_text, timeline, LINES)


def test_other_places_are_offered_when_the_scores_are_not_clear(monkeypatch):
    # "country" is only in line 16. It shares the word, but the model gave its passage no points.
    long, lines = topic_model(monkeypatch, {"mother": 8, "country": 2})
    edits, reply, _ = edit_chat.plan_edits("Cut the part about his mother country", long, lines)
    assert [(item["label"], item["sure"]) for item in edits] == [
        ("Maybe: cut line 6", False),
        ("Maybe: cut line 16", False),
    ]
    assert "Press Listen" in reply
    assert apply_accepted(long, make_proposal(long, 0, lines, edits, "x"))[0] == long


def test_a_part_starts_where_it_makes_sense():
    words = [
        "I lived abroad.",
        "My mother had no money.",
        "But she wanted more.",
        "So she taught me.",
    ]
    lines = [{"start": i, "end": i + 1, "text": text} for i, text in enumerate(words)]
    assert edit_chat._whole_story(range(3, 4), lines, range(4)) == range(1, 4)
    assert edit_chat._whole_story(range(3, 4), lines, range(3, 4)) == range(3, 4)
    assert edit_chat._whole_story(range(1, 2), lines, range(4)) == range(1, 2)


def test_bring_back_returns_the_whole_cut():
    missing = [2, 3, 4, 5, 6, 20]
    assert edit_chat._missing_part(range(3, 7), missing) == range(2, 7)
    assert edit_chat._missing_part(range(6, 9), missing) == range(6, 7)
    assert edit_chat._missing_part(range(8, 12), missing) is None


def test_the_ending_is_more_than_one_sentence(monkeypatch):
    lines = [{"start": i * 4.0, "end": i * 4 + 3.8, "text": "One sentence."} for i in range(12)]
    parts = [range(0, 6), range(6, 11), range(11, 12)]
    monkeypatch.setattr(edit_chat, "split_passages", lambda area: parts)
    assert edit_chat._place_ranges("the opening and the ending", lines) == [
        range(0, 6),
        range(6, 12),
    ]


def test_a_sentence_in_several_lines_stays_whole():
    words = ["You can do it.", "J.K.", "Rowling.", "who wrote a book.", "It sold", "well.", "Next."]
    lines = [{"start": i, "end": i + 1, "text": text} for i, text in enumerate(words)]
    assert edit_chat._whole_story(range(3, 4), lines, range(7)) == range(1, 4)
    assert edit_chat._whole_story(range(3, 5), lines, range(7)) == range(1, 6)


def test_one_part_in_several_places_is_the_choice_of_the_user(monkeypatch):
    long, lines = topic_model(monkeypatch, {"mother": 9, "country": 9})
    edits, reply, _ = edit_chat.plan_edits("Cut the part about his family", long, lines)
    assert [item["label"] for item in edits] == ["Maybe: cut line 6", "Maybe: cut line 16"]
    assert not any(item["sure"] for item in edits) and "choose the right one" in reply
    # These words ask for every place.
    for request in ("Cut everything about his family", "Cut the parts about his family"):
        edits, reply, _ = edit_chat.plan_edits(request, long, lines)
        assert len(edits) == 2 and all(item["sure"] for item in edits) and not reply


def test_what_was_cut_comes_back_without_doubt(monkeypatch):
    # The model gives a low score, but the user cut exactly this part before.
    long, lines = topic_model(monkeypatch, {"mother": 5, "4:30": 5, "picnic": 5})
    cut = apply_op(long, {"type": "remove", **line_range(long, lines, 5, 8)})
    edits, reply, _ = edit_chat.plan_edits("Bring back the part about his mother", cut, lines)
    assert [(item["label"], item["sure"]) for item in edits] == [("Bring back lines 6 to 9", True)]
    assert not reply


def test_captions_for_editors_are_easy_to_read():
    lines = [
        {"start": 0.0, "end": 0.5, "text": "J.K."},
        {"start": 0.5, "end": 1.1, "text": "Rowling."},
        {"start": 2.4, "end": 4.0, "text": "Nobody wanted her book."},
        {"start": 5.0, "end": 13.0, "text": "one two three four five six " * 5},
    ]
    blocks = to_srt(new_timeline(Fraction(30), 16), lines).strip().split("\n\n")
    assert blocks[0].endswith("--> 00:00:01,100\nJ.K. Rowling.")
    assert blocks[1].endswith("Nobody wanted her book.")
    texts = [block.split("\n")[2:] for block in blocks]
    assert len(blocks) == 4 and all(len(row) <= 42 for text in texts for row in text)
    assert all(len(text) <= 2 for text in texts)
    assert blocks[2].split(" --> ")[1][:12] == blocks[3].split("\n")[1][:12]
    assert "--> 00:00:13,000" in blocks[3]


@pytest.mark.parametrize(("width", "rows"), [(42, 2), (42, 1), (30, 1), (24, 1)])
def test_no_caption_is_left_with_one_word(width, rows):
    text = "Neither of her parents had gone to college, and they didn't have a lot of money."
    parts = split_caption(text, width, rows)
    assert " ".join(" ".join(parts).split()) == text
    assert all(len(row) <= width for part in parts for row in part.split("\n"))
    assert all(len(part.split("\n")) <= rows for part in parts)
    assert min(map(len, parts)) > max(map(len, parts)) * 0.5
    assert split_caption("", width) == [""] and split_caption("Hello.", width) == ["Hello."]


def test_the_edges_of_a_suggestion_can_be_moved(timeline):
    edits = [
        {"op": {"type": "remove", **line_range(timeline, LINES, 1, 2)}, "label": "Cut lines 2 to 3"}
    ]
    proposal = make_proposal(timeline, 0, LINES, edits, "x")
    move_edges(timeline, LINES, proposal, 1, 1, 1)
    change = proposal["changes"][0]
    assert change["removed"] == [2, 3] and change["label"] == "Cut lines 3 to 4"
    assert heard(apply_accepted(timeline, proposal)[0], LINES) == [0, 1, 4]
    move_edges(timeline, LINES, proposal, 1, 0, -1)
    assert change["removed"] == [2] and change["label"] == "Cut line 3"
    for start, end in ((1, 0), (0, 5), (-9, 0), (-2, 2)):
        with pytest.raises(EditError):
            move_edges(timeline, LINES, proposal, 1, start, end)
    assert change["removed"] == [2]

    clip = make_clip_proposal(timeline, 0, LINES, [(3.1, 9.1)], "x")
    move_edges(timeline, LINES, clip, 1, -1, 0)
    assert clip["changes"][0]["added"] == [0, 1, 2]
    assert heard(apply_accepted(timeline, clip)[0], LINES) == [0, 1, 2]

    only = {"type": "keep_only", "parts": [line_range(timeline, LINES, 1, 1)]}
    keep = make_proposal(
        timeline, 0, LINES, [{"op": only, "label": "Keep only 1 part: line 2"}], "x"
    )
    move_edges(timeline, LINES, keep, 1, 0, 1)
    assert keep["changes"][0]["label"] == "Keep only 1 part: lines 2 to 3"
    assert heard(apply_accepted(timeline, keep)[0], LINES) == [1, 2]


def test_normal_speech_does_not_pull_in_the_lines_before():
    words = ["First point.", "It is like this.", "That is why.", "They like you less.", "She left."]
    lines = [{"start": i, "end": i + 1, "text": text} for i, text in enumerate(words)]
    assert edit_chat._whole_story(range(3, 4), lines, range(5)) == range(3, 4)
    assert edit_chat._whole_story(range(4, 5), lines, range(5)) == range(3, 5)


def test_a_topic_part_inside_another_part_is_not_listed_twice(monkeypatch):
    from core import edit_chat

    lines = [{"start": n, "end": n + 0.9, "text": f"Line {n} is here."} for n in range(20)]
    timeline = new_timeline(Fraction(25), 20)
    hits = [(range(4, 10), 9, True), (range(7, 10), 9, True)]
    monkeypatch.setattr(edit_chat, "find_topic", lambda *args: hits)
    monkeypatch.setattr(edit_chat, "_is_about", lambda *args: True)
    [edit], _, _ = edit_chat.plan_edits("Keep only the part about process.", timeline, lines)
    assert edit["label"] == "Keep only 1 part: lines 5 to 10" and len(edit["op"]["parts"]) == 1
