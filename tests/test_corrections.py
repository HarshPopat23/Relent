"""Correct a word of the transcript, in one place or everywhere, and take it back."""

from copy import deepcopy
from fractions import Fraction

import pytest
from starlette.testclient import TestClient

import server
from core import corrections, vector_store
from core.timeline import apply_op, new_timeline, output_captions, output_words


def _line(text, start=0.0):
    words = [[start + 0.3 * n, start + 0.3 * n + 0.25, w] for n, w in enumerate(text.split())]
    return {"start": start, "end": words[-1][1], "text": text, "words": words}


def _result():
    lines = [_line("He is in the Kane Mutiny,"), _line("and Kane\u2019s ship is not kane.", 3)]
    return {"segments": lines, "transcript": " ".join(line["text"] for line in lines)}


def _change(result, line, word, was, text, everywhere=False):
    changes = corrections.changes_for(result["segments"], line, word, was, text, everywhere)
    corrections.apply(result, changes)
    return changes


def test_one_word_changes_and_keeps_its_signs_and_its_time():
    result = _result()
    times = [word[:2] for word in result["segments"][0]["words"]]
    _change(result, 0, 5, "Mutiny,", "Mutineers")
    assert result["segments"][0]["text"] == "He is in the Kane Mutineers,"
    assert result["transcript"].startswith("He is in the Kane Mutineers, and Kane")
    assert [word[:2] for word in result["segments"][0]["words"]] == times


def test_a_word_changes_everywhere_and_goes_back():
    result = _result()
    before = deepcopy(result)
    changes = _change(result, 0, 4, "Kane", "Caine", True)
    assert len(changes) == 3
    assert result["transcript"] == "He is in the Caine Mutiny, and Caine\u2019s ship is not Caine."
    corrections.apply(result, corrections.reverse(changes))
    assert result == before


def test_the_user_can_write_a_sign_and_a_space():
    result = _result()
    _change(result, 1, 5, "kane.", "Michael Caine?")
    assert corrections.words_of(result["segments"][1])[5] == "Michael Caine?"
    assert result["segments"][1]["text"].endswith("is not Michael Caine?")
    # The word with a space is still one word, so its number and its time stay right.
    _change(result, 1, 5, "Michael Caine?", "Caine")
    assert result["segments"][1]["text"].endswith("is not Caine?")


def test_a_big_letter_at_the_start_of_a_sentence_stays():
    result = {"segments": [_line("the ship"), _line("The sea")]}
    _change(result, 0, 0, "the", "a", True)
    assert [line["text"] for line in result["segments"]] == ["a ship", "A sea"]


@pytest.mark.parametrize("text", ["", "  ", "?!", "x" * 61, "Kane", None])
def test_a_correction_needs_another_real_word(text):
    with pytest.raises(corrections.CorrectionError):
        _change(_result(), 0, 4, "Kane", text)


def test_an_old_page_changes_nothing():
    result = _result()
    before = deepcopy(result)
    for line, word, was in ((0, 4, "Cane"), (0, 40, "Kane"), (9, 0, "Kane")):
        with pytest.raises(corrections.OldWord):
            _change(result, line, word, was, "Caine")
    good = {"line": 0, "word": 4, "was": "Kane", "text": "Caine"}
    with pytest.raises(corrections.OldWord):
        corrections.apply(result, [good, {**good, "word": 3}])
    assert result == before


def test_a_line_without_word_times():
    result = {"segments": [{"start": 0, "end": 2, "text": "in  the Kane Mutiny"}]}
    _change(result, 0, 2, "Kane", "Caine")
    assert result["segments"][0]["text"] == "in  the Caine Mutiny"
    with pytest.raises(corrections.CorrectionError):
        _change(result, 0, 2, "Caine", "Michael Caine")


def test_all_captions_use_the_right_word():
    result = _result()
    _change(result, 0, 4, "Kane", "Caine", True)
    timeline = apply_op(new_timeline(Fraction(25), 8), {"type": "set", "captions": True})
    assert "Caine" in [word["text"] for word in output_words(timeline, result["segments"])]
    assert "Caine Mutiny" in output_captions(timeline, result["segments"])[0]["text"]


def test_correct_a_word_in_the_app(tmp_path, monkeypatch):
    forgotten = []
    monkeypatch.setattr(vector_store, "delete_vector_store", forgotten.append)
    with TestClient(server.create_app(data_dir=tmp_path), base_url="http://127.0.0.1") as client:
        store = client.app.state.store
        timeline = new_timeline(Fraction(25), 8)
        project = store.create_project("Talk", None, {"title": "Talk", **_result()}, timeline)
        url = f"/api/projects/{project}"
        body = {"line": 0, "word": 4, "was": "Kane", "text": "Michael Caine", "everywhere": True}
        answer = client.post(f"{url}/words", json=body)
        assert answer.status_code == 200, answer.text
        data = answer.json()
        assert data["changed"] == 3 and forgotten == [project]
        assert data["segments"][0]["tokens"][4] == "Michael Caine"
        assert data["timeline"] == timeline and data["can_undo"] is False
        assert "Michael Caine" in client.get(url).json()["transcript"]
        # The page is old now.
        assert client.post(f"{url}/words", json=body).status_code == 409
        back = client.post(f"{url}/words", json={"changes": data["undo"]})
        assert back.status_code == 200
        assert client.get(url).json()["transcript"] == _result()["transcript"]
        assert "tokens" not in back.json()["segments"][0]
        for bad in (
            [],
            {"line": 0},
            {**body, "line": True},
            {**body, "text": "?"},
            {**body, "everywhere": "yes"},
            {"changes": []},
            {"changes": [{**body, "text": " "}]},
        ):
            assert client.post(f"{url}/words", json=bad).status_code in {400, 422}
        assert client.get(url).json()["transcript"] == _result()["transcript"]


def test_the_font_of_each_style(tmp_path):
    with TestClient(server.create_app(data_dir=tmp_path), base_url="http://127.0.0.1") as client:
        fonts = [client.get(f"/api/caption-font{end}") for end in ("", "/spotlight")]
        assert [font.status_code for font in fonts] == [200, 200]
        assert fonts[0].content[:4] == fonts[1].content[:4] == b"OTTO"
        assert fonts[0].content != fonts[1].content
        assert client.get("/api/caption-font/other").status_code == 404
