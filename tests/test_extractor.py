"""Unit tests for core/extractor.py."""

from core.extractor import (
    extract_action_items,
    extract_key_decisions,
    extract_questions,
)


def test_extractor_empty_guards():
    """Verify fallback messages when transcript is empty."""
    assert extract_action_items("") == "No action items found."
    assert extract_action_items("   ") == "No action items found."
    assert extract_key_decisions("") == "No key decisions found."
    assert extract_questions("") == "No open questions found."
