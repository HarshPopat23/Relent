"""Unit tests for core/vector_store.py."""

from unittest.mock import MagicMock, patch


def test_vector_store_receives_split_text():
    """Verify build_vector_store splits the transcript before indexing it."""
    import core.vector_store as vs

    chroma = MagicMock()
    with patch.object(vs, "get_embeddings", return_value=MagicMock()):
        with patch.dict("sys.modules", {"langchain_chroma": MagicMock(Chroma=chroma)}):
            assert vs.build_vector_store("Relent AI is a local video assistant. " * 50) is not None
    texts = chroma.from_texts.call_args.kwargs["texts"]
    assert len(texts) > 1
    assert all(len(text) <= 500 for text in texts)
