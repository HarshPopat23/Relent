"""Pytest shared test fixtures and mock objects for Relent AI."""

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    import pytest

    fixture_decorator = pytest.fixture
except ImportError:

    def fixture_decorator(func):
        return func


if sys.platform == "win32":
    # Windows gives each connection a local port. When that port is one that Hyper-V, WSL or Docker
    # has reserved, connecting fails with error 10013, and the next port works. Only the tests'
    # own connections on this computer are tried again. Every other error is still raised.
    import socket

    # Windows gives the ports in order and reserves them in blocks of 100, often several in a row.
    TRIES = 600

    def _try_again(method):
        def call(self, address):
            for attempt in range(TRIES):
                try:
                    return method(self, address)
                except PermissionError as exc:
                    here = isinstance(address, tuple) and address[0] in (
                        "127.0.0.1",
                        "::1",
                        "localhost",
                    )
                    if getattr(exc, "winerror", None) != 10013 or not here or attempt == TRIES - 1:
                        raise

        return call

    socket.socket.bind = _try_again(socket.socket.bind)

    # A socket that failed to connect keeps its blocked port, so trying again with the same socket
    # cannot help. HTTP clients connect with this function, so give them a new socket each time.
    _connection = socket.create_connection

    def _new_connection(address, *args, **kwargs):
        for attempt in range(TRIES):
            try:
                return _connection(address, *args, **kwargs)
            except PermissionError as exc:
                here = address[0] in ("127.0.0.1", "::1", "localhost")
                if getattr(exc, "winerror", None) != 10013 or not here or attempt == TRIES - 1:
                    raise

    socket.create_connection = _new_connection

    # An event loop makes a pair of connected sockets. Its port is fixed after bind, so a pair that
    # fails needs new sockets.
    _pair = socket.socketpair

    def _new_pair(*args, **kwargs):
        for attempt in range(TRIES):
            try:
                return _pair(*args, **kwargs)
            except PermissionError as exc:
                if getattr(exc, "winerror", None) != 10013 or attempt == TRIES - 1:
                    raise

    socket.socketpair = _new_pair


def _local_server(handler) -> ThreadingHTTPServer:
    """A server on a free port. Windows can give a port that is reserved, and then listening fails.

    The port is fixed after bind, so only a new server gets another one.
    """
    for _ in range(600):
        try:
            return ThreadingHTTPServer(("127.0.0.1", 0), handler)
        except PermissionError as exc:
            if getattr(exc, "winerror", None) != 10013:
                raise
    raise RuntimeError("Windows gave no usable port.")


def get_sample_segments():
    """Return a mock list of timestamped video segments."""
    return [
        {
            "start": 0.0,
            "end": 14.8,
            "text": "Welcome to Relent AI. Today we demonstrate open-source neural video intelligence.",
        },
        {
            "start": 15.0,
            "end": 45.2,
            "text": "We support universal ingestion, speech transcription, and Map-Reduce summarization.",
        },
        {
            "start": 45.5,
            "end": 90.0,
            "text": "You can also cut AI highlight reels using plain natural language instructions.",
        },
        {
            "start": 90.5,
            "end": 120.0,
            "text": "Action item: Deploy the updated container by Friday and verify GPU acceleration.",
        },
    ]


def get_sample_transcript(sample_segments=None):
    """Return merged text transcript of sample segments."""
    if sample_segments is None:
        sample_segments = get_sample_segments()
    return " ".join(s["text"] for s in sample_segments)


def get_sample_pipeline_result(sample_segments=None, sample_transcript=None):
    """Return a full mock pipeline result dictionary."""
    if sample_segments is None:
        sample_segments = get_sample_segments()
    if sample_transcript is None:
        sample_transcript = get_sample_transcript(sample_segments)

    return {
        "title": "Relent AI Launch & Demo",
        "subtitle": "Overview of Neural Video Intelligence Platform",
        "summary": "### Overview\nRelent AI provides on-device video intelligence.\n\n### Key Takeaways\n- 100% Local\n- Fast transcription\n- Automatic reel clipping",
        "action_items": "1. Deploy the updated container by Friday (Owner: DevOps Team, Deadline: Friday)",
        "key_decisions": "1. Standardize on Ollama for local LLM inference",
        "open_questions": "1. What is the target timeline for multi-GPU streaming?",
        "transcript": sample_transcript,
        "segments": sample_segments,
        "video_path": "downloads/sample_video.mp4",
        "rag_chain": None,
    }


@fixture_decorator
def sample_segments():
    return get_sample_segments()


@fixture_decorator
def sample_transcript(sample_segments):
    return get_sample_transcript(sample_segments)


@fixture_decorator
def sample_pipeline_result(sample_segments, sample_transcript):
    return get_sample_pipeline_result(sample_segments, sample_transcript)


class FakeOpenAIServer:
    """A local HTTP server that speaks the OpenAI API, so tests use the real SDK."""

    def __init__(self):
        self.requests = []
        self.replies = {}  # model name -> text, None for an empty answer, or an HTTP status
        self.default = "answer"
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(
                    {"path": self.path, "auth": self.headers.get("Authorization"), **body}
                )
                reply = fake.replies.get(body["model"], fake.default)
                if self.path.endswith("/embeddings") and not isinstance(reply, int):
                    # Reversed on purpose: clients must order by index, not by position.
                    rows = [
                        {"object": "embedding", "index": i, "embedding": fake.vector(text)}
                        for i, text in enumerate(body["input"])
                    ]
                    status, data = 200, {"object": "list", "model": body["model"]}
                    data["data"] = rows[::-1]
                    data["usage"] = {"prompt_tokens": 1, "total_tokens": 1}
                elif isinstance(reply, int):
                    status, data = reply, {"error": {"message": "secret upstream detail"}}
                else:
                    message = {"role": "assistant", "content": reply}
                    choice = {"index": 0, "finish_reason": "stop", "message": message}
                    status = 200
                    data = {"id": "1", "object": "chat.completion", "created": 0}
                    data |= {"model": body["model"], "choices": [choice]}
                payload = json.dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self._server = _local_server(Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    @staticmethod
    def vector(text):
        """Count a few topic words, so similar texts get similar vectors."""
        words = ("acid", "base", "salt", "metal")
        return [float(text.lower().count(word)) for word in words] + [0.01]

    def close(self):
        self._server.shutdown()
        self._server.server_close()


@fixture_decorator
def fake_openai(monkeypatch):
    server = FakeOpenAIServer()
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr("core.llm.LLM_API_KEY", "test-key")
    monkeypatch.setattr("core.llm.LLM_BASE_URL", server.url + "/v1")
    monkeypatch.setattr("core.embeddings.EMBEDDING_BASE_URL", server.url + "/v1")
    monkeypatch.setattr("core.llm.LLM_MODEL", "primary")
    monkeypatch.setattr("core.llm.LLM_FALLBACK_MODEL", "backup")
    yield server
    server.close()


@pytest.fixture(autouse=True)
def no_meaning_model(monkeypatch):
    """The .env of the user can turn this check on. A test must never call that model."""
    monkeypatch.delenv("MEANING_MODEL", raising=False)


@pytest.fixture(autouse=True)
def no_search_model_for_ranking(monkeypatch):
    """Ranking works without the search model. Tests that need it put their own in place."""
    from core import script_generator
    from core.embeddings import EmbeddingError

    def missing(*args):
        raise EmbeddingError("not in tests")

    monkeypatch.setattr(script_generator, "embed_query", missing)
    monkeypatch.setattr(script_generator, "embed_documents", missing)


@pytest.fixture(autouse=True)
def no_second_reading(monkeypatch):
    """It would ask the real model of the user. Tests that need it turn it on again."""
    from core import finder

    monkeypatch.setattr(finder, "SECOND_READING", False)
