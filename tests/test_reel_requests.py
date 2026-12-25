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
    monkeypatch.setattr(sg, "_select_from_batch", lambda *args: [])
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
    monkeypatch.setattr(sg, "_select_from_batch", lambda *args: pytest.fail("must not call model"))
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


def test_reel_endpoint_returns_422_for_a_failed_request(monkeypatch):
    monkeypatch.setitem(
        server.session_state, "result", {"segments": make_segments(3), "video_path": "x.mp4"}
    )
    with TestClient(server.app, base_url="http://127.0.0.1:8000") as client:
        response = client.post("/api/reel", json={"request": "remove all silences"})
    assert response.status_code == 422
    assert response.json()["error"]
    assert response.json()["reel_url"] is None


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


def test_long_video_is_covered_when_everything_matches(monkeypatch):
    monkeypatch.setattr(sg, "_select_from_batch", lambda batch, *args: list(batch))
    segments = make_segments(240)  # 20 minutes, four batches
    selected = sg.select_segments_for_request(segments, "60 second reel")
    assert sum(s["end"] - s["start"] for s in selected) == 60
    assert {int(s["start"] // 300) for s in selected} == {0, 1, 2, 3}
    assert selected == sorted(selected, key=lambda s: s["start"])


def test_final_ranking_prefers_the_best_moment_wherever_it_is(monkeypatch):
    segments = make_segments(240)
    best = segments[200]

    def rank(batch, *args):
        return sorted(batch, key=lambda s: s is not best)

    monkeypatch.setattr(sg, "_select_from_batch", rank)
    assert sg.select_segments_for_request(segments, "5 second reel") == [best]


def test_failed_final_ranking_keeps_the_balanced_order(monkeypatch):
    calls = []

    def rank(batch, *args):
        calls.append(len(batch))
        if len(calls) == 5:
            raise sg.ReelSelectionError("unreadable")
        return list(batch)

    monkeypatch.setattr(sg, "_select_from_batch", rank)
    selected = sg.select_segments_for_request(make_segments(240), "60 second reel")
    assert calls == [60, 60, 60, 60, 60]
    assert {int(s["start"] // 300) for s in selected} == {0, 1, 2, 3}


def test_short_video_makes_one_model_call(monkeypatch):
    calls = []
    monkeypatch.setattr(sg, "_select_from_batch", lambda batch, *a: calls.append(1) or list(batch))
    sg.select_segments_for_request(make_segments(60), "60 second reel")
    assert len(calls) == 1
