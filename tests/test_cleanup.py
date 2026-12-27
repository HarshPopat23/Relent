"""Remove pauses and filler words."""

from fractions import Fraction

import numpy
import pytest

from core import cleanup
from core.review import apply_accepted, heard, make_proposal
from core.timeline import EditError, apply_op, new_timeline, output_captions, total_frames


@pytest.mark.parametrize(
    "request_text, kinds",
    [
        ("Remove pauses and ums", {"pauses", "fillers"}),
        ("please cut out all the long silences from this video", {"pauses"}),
        ("Remove filler words", {"fillers"}),
        ("get rid of every uh and um.", {"fillers"}),
        ("Trim the dead air", {"pauses"}),
        ("Cut the part about silence", set()),
        ("Cut the pause after his joke", set()),
        ("Cut the first 10 seconds", set()),
        ("Do not cut the pauses", set()),
        ("Make it better", set()),
        ("Clean up the video", set()),
    ],
)
def test_only_a_clear_request_removes_pauses(request_text, kinds):
    assert cleanup.wanted(request_text) == kinds


def words(*rows):
    lines = []
    for row in rows:
        lines.append(
            {
                "start": row[0][0],
                "end": row[-1][1],
                "text": " ".join(word[2] for word in row),
                "words": [list(word) for word in row],
            }
        )
    return lines


LINES = words(
    [(0.5, 0.8, "Um,"), (1.0, 1.3, "So"), (1.3, 1.6, "today"), (1.6, 1.9, "uh"), (2.0, 2.4, "we")]
    # The full stop came late, in the middle of the pause.
    + [(2.4, 4.0, "start.")],
    [(6.0, 6.4, "It"), (6.4, 6.8, "is"), (6.8, 7.4, "easy.")],
)


def sound(lines, seconds, music=None):
    rate = cleanup.SOUND_RATE
    noise = numpy.random.default_rng(0)
    samples = noise.normal(0, 15, seconds * rate)
    for line in lines:
        for start, end, _ in line["words"]:
            end = min(end, start + 0.5)
            first, last = int(start * rate), int(end * rate)
            samples[first:last] += noise.normal(0, 4000, last - first)
    if music:
        first, last = (int(value * rate) for value in music)
        samples[first:last] += noise.normal(0, 3000, last - first)
    return samples.astype(numpy.int16)


def test_a_pause_is_found_in_the_sound():
    found = [part for part in cleanup.find_pauses(sound(LINES, 8), LINES) if part[1] < 7]
    assert len(found) == 1 and found[0] == pytest.approx((3.05, 5.85), abs=0.05)
    # Music between two sentences is not a pause.
    loud = cleanup.find_pauses(sound(LINES, 8, music=(2.9, 6.0)), LINES)
    assert not any(3 < start < 6 for start, _ in loud)
    assert cleanup.find_pauses(numpy.zeros(0, numpy.int16), LINES) == []
    assert cleanup.find_pauses(sound(LINES, 8), []) == []


def test_pauses_and_fillers_become_two_choices_and_captions_follow():
    timeline = new_timeline(Fraction(25), 8)
    edits, reply = cleanup.plan({"pauses", "fillers"}, timeline, LINES, sound(LINES, 8))
    assert [edit["op"]["type"] for edit in edits] == ["remove_parts"] * 2 and not reply
    assert "pause" in edits[0]["label"] and edits[1]["label"].startswith("Cut 2 filler words")
    proposal = make_proposal(timeline, 0, LINES, edits, "Remove pauses and ums")
    result, failed = apply_accepted(timeline, proposal)
    assert not failed and total_frames(result) < total_frames(timeline) - 60
    assert heard(result, LINES) == [0, 1]
    cues = output_captions({**result, "captions": True}, LINES)
    assert [cue["text"] for cue in cues] == ["So today we start.", "It is easy."]
    assert all(cue["end"] > cue["start"] for cue in cues)
    assert cues[0]["end"] <= cues[1]["start"]


def test_speech_between_two_cuts_is_never_lost():
    # "I" is only 0.2 seconds long, between two fillers.
    lines = words([(1, 1.4, "um"), (1.5, 1.7, "I"), (1.8, 2.2, "uh"), (2.3, 2.7, "know.")])
    timeline = new_timeline(Fraction(25), 4)
    [edit], _ = cleanup.plan({"fillers"}, timeline, lines, numpy.zeros(0, numpy.int16))
    result = apply_op(timeline, edit["op"])
    middle = round(1.6 * 25)
    assert any(clip["in"] <= middle < clip["out"] for clip in result["clips"])


def test_old_projects_without_word_times_get_an_explanation():
    lines = [
        {"start": 0, "end": 1, "text": "Um"},
        {"start": 1.2, "end": 3, "text": "Um, hello there."},
    ]
    timeline = new_timeline(Fraction(25), 4)
    edits, reply = cleanup.plan({"fillers"}, timeline, lines, numpy.zeros(0, numpy.int16))
    assert edits[0]["label"].startswith("Cut 1 filler word,") and "no word times" in reply


def test_a_list_of_parts_is_checked():
    timeline = new_timeline(Fraction(25), 4)
    for parts in (None, [], ["x"], [{"in": 5, "out": 5}], [{"in": 0, "out": 100}]):
        with pytest.raises(EditError):
            apply_op(timeline, {"type": "remove_parts", "parts": parts})
