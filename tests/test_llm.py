"""Unit tests for core/llm.py."""

import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from core.llm import (
    FALLBACK_MODEL,
    PRIMARY_MODEL,
    create_ollama_instance,
    get_llm,
    is_indic_language,
)


def test_default_models():
    """Verify default model names are set to Qwen3.5 4B and Sarvam-M."""
    assert "qwen3.5:4b" in PRIMARY_MODEL.lower()
    assert "sarvam" in FALLBACK_MODEL.lower()


def test_is_indic_language():
    """Verify Indic language detection."""
    assert is_indic_language("hindi") is True
    assert is_indic_language("hinglish") is True
    assert is_indic_language("bengali") is True
    assert is_indic_language("english") is False
    assert is_indic_language("french") is False
    assert is_indic_language(None) is False


class _FakeChatOllama(FakeListChatModel):
    """Real LangChain chat model that stands in for ChatOllama without a server."""

    model: str
    responses: list[str] = ["unused"]

    def _call(self, messages, stop=None, run_manager=None, **kwargs):
        _CALLS.append(self.model)
        if self.model in _BROKEN:
            raise RuntimeError(f"{self.model} is unavailable")
        return _REPLIES.get(self.model, f"answer from {self.model}")


_CALLS: list[str] = []
_BROKEN: set[str] = set()
_REPLIES: dict[str, str] = {}


@pytest.fixture
def fake_ollama(monkeypatch):
    _CALLS.clear()
    _BROKEN.clear()
    _REPLIES.clear()
    monkeypatch.setattr(
        "core.llm.create_ollama_instance",
        lambda model_name, **kwargs: _FakeChatOllama(model=model_name),
    )


def _run_chain(**kwargs):
    llm = get_llm(model="primary", fallback_model="backup", **kwargs)
    chain = ChatPromptTemplate.from_messages([("human", "{text}")]) | llm | StrOutputParser()
    return chain.invoke({"text": "hello"})


def test_chain_uses_primary(fake_ollama):
    assert _run_chain() == "answer from primary"
    assert _CALLS == ["primary"]


def test_chain_falls_back_when_primary_fails(fake_ollama):
    _BROKEN.add("primary")
    assert _run_chain() == "answer from backup"
    assert _CALLS == ["primary", "backup"]


def test_chain_prefers_fallback_model_for_hindi(fake_ollama):
    assert _run_chain(language="hindi") == "answer from backup"
    assert _CALLS == ["backup"]


def test_chain_raises_when_both_models_fail(fake_ollama):
    _BROKEN.update({"primary", "backup"})
    with pytest.raises(RuntimeError, match="primary is unavailable"):
        _run_chain()


def test_every_feature_builds_a_real_chain(fake_ollama):
    """Regression: these all raised TypeError while the LLM was not a Runnable."""
    from core import extractor, script_generator, summarizer

    text = "A short transcript about chemistry."
    for feature in (
        summarizer.generate_title,
        summarizer.generate_subtitle,
        summarizer.summarize,
        extractor.extract_action_items,
        extractor.extract_key_decisions,
        extractor.extract_questions,
    ):
        assert feature(text).startswith("answer from")

    _REPLIES[script_generator.OLLAMA_MODEL] = '{"segment_ids": [1]}'
    segments = [
        {"start": 0.0, "end": 5.0, "text": "intro"},
        {"start": 5.0, "end": 10.0, "text": "main point"},
    ]
    assert script_generator.select_segments_for_request(segments, "main point") == [segments[1]]


def test_rag_chain_answers_with_a_real_chain(fake_ollama, monkeypatch):
    from core import rag_engine

    monkeypatch.setattr("core.vector_store.build_vector_store", lambda transcript: None)
    monkeypatch.setattr(
        "core.vector_store.get_retriever",
        lambda store, k=4: RunnableLambda(lambda q: [SimpleNamespace(page_content="context")]),
    )
    chain = rag_engine.build_rag_chain("transcript")
    assert rag_engine.ask_question(chain, "what?").startswith("answer from")


def test_create_ollama_instance_gpu_detection():
    """Verify create_ollama_instance respects OLLAMA_NUM_GPU."""
    mock_chat_ollama = MagicMock()
    with patch.dict("sys.modules", {"langchain_ollama": MagicMock(ChatOllama=mock_chat_ollama)}):
        with patch.dict(os.environ, {"OLLAMA_NUM_GPU": "0"}):
            create_ollama_instance("qwen2.5:72b-instruct-q4_K_M")
            mock_chat_ollama.assert_called_once()
            kwargs = mock_chat_ollama.call_args.kwargs
            assert kwargs.get("num_gpu") == 0
            assert "72b" in kwargs.get("model", "")
