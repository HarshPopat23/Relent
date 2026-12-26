"""Behaviour of reel requests: failures, durations, and coverage of long videos."""

import pytest
from starlette.testclient import TestClient

import server
from core import script_generator as sg
from main import run_reel_pipeline


def make_segments(count, seconds=5.0):
    return [
        {"start": i * seconds, "end": (i + 1) * seconds, "text": f"segment {i}"}
        for i in range(count)
    ]


def test_no_match_reports_an_error_and_renders_nothing(monkeypatch):
    monkeypatch.setattr(
        sg, "_score_batch", lambda parts, *args: dict.fromkeys(range(len(parts)), 0)
    )
    monkeypatch.setattr("main.build_reel", lambda *args: pytest.fail("must not render"))
    result = run_reel_pipeline({"segments": make_segments(240), "video_path": "x.mp4"}, "dragons")
    assert result["error"]
    assert result["reel_path"] is None
    assert result["selected_segments"] == []


@pytest.mark.parametrize(
    "request_text",
    [
        "remove all silences",
        "Please remove filler words",
        "cut from 1:10 to 1:30",
        "trim the first 30 seconds",
    ],
)
def test_unsupported_edits_are_refused_before_calling_the_model(monkeypatch, request_text):
    monkeypatch.setattr(sg, "_mark_batch", lambda *args: pytest.fail("must not call model"))
    monkeypatch.setattr(sg, "_score_batch", lambda *args: pytest.fail("must not call model"))
    with pytest.raises(sg.ReelSelectionError, match="topic"):
        sg.select_segments_for_request(make_segments(3), request_text)


@pytest.mark.parametrize(
    "request_text",
    [
        "60 second reel about removing silences",
        "clip about noise pollution",
        "keep it about pricing",
    ],
)
def test_topics_that_mention_editing_words_are_allowed(request_text):
    sg._reject_unsupported_edit(request_text)


def test_unreadable_model_output_is_an_error_but_empty_list_is_not():
    with pytest.raises(sg.ReelSelectionError):
        sg._extract_id_list_ordered("Sorry, I cannot do that.", max_id=5)
    assert sg._extract_id_list_ordered('{"segment_ids": []}', max_id=5) == []


def test_reel_endpoint_fails_job_for_an_unsupported_request(tmp_path):
    import time
    from fractions import Fraction

    from core.timeline import new_timeline

    app = server.create_app(data_dir=tmp_path / "data", vector_dir=tmp_path / "vector_db")
    project_id = app.state.store.create_project(
        "Test",
        "x.mp4",
        {"segments": make_segments(3), "clips": []},
        new_timeline(Fraction(25, 1), 15.0),
    )
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        response = client.post(
            f"/api/projects/{project_id}/reel", json={"request": "remove all silences"}
        )
        assert response.status_code == 202
        job_id = response.json()["job_id"]
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            job = client.get(f"/api/jobs/{job_id}").json()
            if job["status"] in {"done", "failed", "cancelled"}:
                break
            time.sleep(0.02)
    assert job["status"] == "failed"
    assert job["error"]
    assert "topic" in job["error"].lower()


@pytest.mark.parametrize(
    ("request_text", "expected"),
    [
        ("2 minute summary", 120),
        ("2-minute product summary reel", 120),
        ("2\u2011minute reel", 120),
        ("Extract a 90-second reel", 90),
        ("45s teaser", 45),
        ("30 secs on pricing", 30),
        ("1.5 min recap", 90),
        ("1 minute 30 seconds on acids", 90),
        ("1 min and 15 sec recap", 75),
        ("1m30s teaser", 90),
        ("2min overview", 120),
        ("30-60 second reel", 60),
        ("show 5 minor mistakes", None),
        ("top 10 secrets", None),
        ("3 minerals explained", None),
        ("best of the 90s", None),
        ("what he says in the first 30 seconds", None),
        ("the 2 minute story about acids", 120),
        ("explain the clip at 1:30", None),
        ("0 second reel", None),
        ("make a short reel", None),
    ],
)
def test_requested_duration(request_text, expected):
    assert sg._parse_target_seconds(request_text) == expected


def test_the_best_moment_is_found_in_any_part_of_a_long_video(monkeypatch):
    segments = make_segments(240)

    def score(parts, *args):
        return {i: 9 if "segment 200" in text else 1 for i, text in enumerate(parts)}

    def mark(batch, *args):
        return [i for i, s in enumerate(batch) if 1000 <= s["start"] < 1015], []

    monkeypatch.setattr(sg, "_score_batch", score)
    monkeypatch.setattr(sg, "_mark_batch", mark)
    selected = sg.select_segments_for_request(segments, "30 second reel")
    assert {1000, 1005, 1010} <= {s["start"] for s in selected}
    assert sum(s["end"] - s["start"] for s in selected) <= 34.5


def test_only_likely_passages_are_marked_line_by_line(monkeypatch):
    marked = []
    monkeypatch.setattr(
        sg, "_score_batch", lambda parts, *a: {i: 9 if i == 0 else 1 for i in range(len(parts))}
    )
    monkeypatch.setattr(sg, "_mark_batch", lambda batch, *a: marked.extend(batch) or ([], []))
    segments = make_segments(40)
    selected = sg.select_segments_for_request(segments, "60 second reel")
    assert (
        selected
        == marked
        == [{**line, "line": number} for number, line in enumerate(segments[: len(marked)])]
    )
    assert len(marked) < 20


@pytest.mark.parametrize("answer", ["not json", '{"scores": 5}', '{"subject": "x", "scores": []}'])
def test_lines_are_marked_directly_when_scores_are_unusable(monkeypatch, answer):
    replies = iter([answer, '{"best": [2, 3], "good": []}'])
    monkeypatch.setattr(sg, "chat", lambda *args, **kwargs: next(replies))
    selected = sg.select_segments_for_request(make_segments(8), "10 second reel")
    assert [s["start"] for s in selected] == [10.0, 15.0]


def test_a_long_transcript_is_scored_in_batches_with_the_right_numbers(monkeypatch):
    sizes = []

    def score(parts, *args):
        sizes.append(sum(map(len, parts)))
        return {i: 9 if "segment 700" in text else 0 for i, text in enumerate(parts)}

    monkeypatch.setattr(sg, "_score_batch", score)
    monkeypatch.setattr(sg, "_mark_batch", lambda *args: ([], []))
    selected = sg.select_segments_for_request(make_segments(1200), "30 second reel")
    assert len(sizes) > 1
    assert min(sizes) > max(sizes) / 2
    assert max(sizes) <= sg.MAX_SCORING_CHARACTERS
    assert abs(selected[0]["start"] - 3500) < 60


def test_the_last_passages_of_a_video_are_never_scored_alone():
    texts = ["x" * 400] * 27  # a little more than one request can hold
    batches = sg._even_batches(texts)
    assert [i for batch in batches for i in batch] == list(range(27))
    assert len(batches) == 2
    assert min(map(len, batches)) >= 13
    assert sg._even_batches(["y" * 50_000, "z"]) == [[0], [1]]
    assert sg._even_batches(["short"]) == [[0]]


def test_a_generous_model_must_choose_between_its_favourites(monkeypatch):
    segments = [{**s, "text": f"Sentence number {i}."} for i, s in enumerate(make_segments(60))]
    seen = {}

    def rank(texts, request, title):
        seen["title"] = title
        best = next(i for i, text in enumerate(texts) if "number 40." in text)
        return [best] + [i for i in range(len(texts)) if i != best]

    monkeypatch.setattr(sg, "_score_batch", lambda texts, *a: dict.fromkeys(range(len(texts)), 9))
    monkeypatch.setattr(sg, "_rank", rank)
    monkeypatch.setattr(sg, "_mark_batch", lambda *args: ([], []))
    selected = sg.select_segments_for_request(segments, "30 second reel", "My talk")
    assert 200.0 in {s["start"] for s in selected}
    assert seen["title"] == "My talk"


def test_scores_are_kept_when_the_ranking_is_unusable(monkeypatch):
    replies = iter(["no ranking", '{"best": [], "good": []}'])
    monkeypatch.setattr(sg, "_score_batch", lambda texts, *a: dict.fromkeys(range(len(texts)), 9))
    monkeypatch.setattr(sg, "chat", lambda *args, **kwargs: next(replies))
    assert sg.select_segments_for_request(make_segments(40), "30 second reel")


def test_lines_that_follow_each_other_become_one_piece(monkeypatch):
    """A saved project has no line numbers. The pauses between its sentences must still stay."""
    from core.video_clipper import kept_ranges

    segments = [
        {"start": i * 5.0, "end": i * 5.0 + 4.0, "text": f"Sentence {i}."} for i in range(8)
    ]
    monkeypatch.setattr(
        sg, "_score_batch", lambda parts, *args: dict.fromkeys(range(len(parts)), 9)
    )
    monkeypatch.setattr(sg, "_rank", lambda *args: [])
    monkeypatch.setattr(sg, "_mark_batch", lambda batch, *a: (list(range(len(batch))), []))
    selected = sg.select_segments_for_request(segments, "clip about sentences")
    assert len(selected) == 8 and len(kept_ranges(selected)) == 1
