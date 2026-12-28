"""Language model calls, tested through the real OpenAI SDK against a local server."""

from types import SimpleNamespace

import pytest

import main
from core import extractor, llm, script_generator, summarizer
from core.llm import LLMError, chat


def test_chat_sends_both_messages_to_the_primary_model(fake_openai):
    assert chat("be brief", "hello {not a template}", temperature=0.1) == "answer"
    [request] = fake_openai.requests
    assert request["path"] == "/v1/chat/completions"
    assert request["model"] == "primary"
    assert request["temperature"] == 0.1
    assert request["auth"] == "Bearer test-key"
    assert "reasoning_effort" not in request
    assert [m["content"] for m in request["messages"]] == ["be brief", "hello {not a template}"]


@pytest.mark.parametrize("failure", [404, None, "  "])
def test_fallback_answers_when_the_primary_fails(fake_openai, failure):
    fake_openai.replies = {"primary": failure, "backup": "from backup"}
    assert chat("s", "u") == "from backup"


def test_the_first_error_is_reported_without_upstream_details(fake_openai):
    fake_openai.replies = {"primary": 404, "backup": 400}
    with pytest.raises(LLMError, match="'primary' is not available") as error:
        chat("s", "u")
    assert "secret" not in str(error.value)


def test_unreachable_service_gives_a_clear_error(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr("core.llm.LLM_BASE_URL", "http://127.0.0.1:9/v1")
    with pytest.raises(LLMError, match="Could not reach"):
        chat("s", "u")


@pytest.mark.parametrize(
    ("status", "message"), [(401, "rejected your key"), (402, "no credit"), (429, "rate limit")]
)
def test_account_problems_are_explained(fake_openai, monkeypatch, status, message):
    monkeypatch.setattr("openai._base_client.BaseClient._calculate_retry_timeout", lambda *a: 0)
    monkeypatch.setattr(llm, "LLM_FALLBACK_MODEL", "")
    fake_openai.replies = {"primary": status}
    with pytest.raises(LLMError, match=message) as error:
        chat("s", "u")
    assert "test-key" not in str(error.value)


def test_setup_is_checked_before_slow_work(monkeypatch):
    monkeypatch.setattr(llm, "LLM_API_KEY", "")
    monkeypatch.setattr(llm, "LLM_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setattr("main.process_input", lambda source: pytest.fail("must not start"))
    with pytest.raises(LLMError, match="LLM_API_KEY"):
        main.run_pipeline("video.mp4")

    monkeypatch.setattr(llm, "LLM_BASE_URL", "http://localhost:11434/v1")
    llm.check_llm()

    monkeypatch.setattr(llm, "LLM_BASE_URL", "http://example.com/v1")
    monkeypatch.setattr(llm, "LLM_API_KEY", "key")
    with pytest.raises(LLMError, match="https"):
        llm.check_llm()


def test_service_options(monkeypatch):
    monkeypatch.setattr(llm, "LLM_BASE_URL", "https://openrouter.ai/api/v1")
    options = llm._service_options("openai/gpt-oss-20b")
    assert options["reasoning_effort"] == "low"
    assert options["extra_body"]["provider"]["data_collection"] == "deny"
    monkeypatch.setattr(llm, "LLM_BASE_URL", "http://localhost:11434/v1")
    assert llm._service_options("qwen2.5:3b-instruct") == {}


def test_summary_covers_every_part_then_combines_them(fake_openai):
    transcript = "Acids donate protons to bases. " * 250
    parts = len(summarizer.split_transcript(transcript))
    assert parts > 1
    assert summarizer.summarize(transcript) == "answer"
    assert len(fake_openai.requests) == parts + 1
    assert "Key Takeaways" in fake_openai.requests[-1]["messages"][0]["content"]


def test_titles_lose_their_quotes(fake_openai):
    fake_openai.default = '"Acids and Bases"'
    assert summarizer.generate_title("text") == "Acids and Bases"
    assert summarizer.generate_subtitle("text") == "Acids and Bases"


def test_extractors_send_the_transcript(fake_openai):
    for extract in (
        extractor.extract_action_items,
        extractor.extract_key_decisions,
        extractor.extract_questions,
    ):
        assert extract("Riya will send the notes.") == "answer"
        assert fake_openai.requests[-1]["messages"][1]["content"] == "Riya will send the notes."


def test_reel_selection_requires_json_and_returns_the_chosen_segments(fake_openai):
    fake_openai.default = '{"best": [1], "good": []}'  # the scoring step cannot use this answer
    segments = [
        {"start": 0.0, "end": 30.0, "text": "intro"},
        {"start": 40.0, "end": 45.0, "text": "main {point}"},
    ]
    picked = script_generator.select_segments_for_request(segments, "10 second main point")
    assert picked == [{**segments[1], "line": 1}]
    assert len(fake_openai.requests) == 2
    for request in fake_openai.requests:
        assert request["response_format"]["json_schema"]["strict"] is True
        assert "main {point}" in request["messages"][1]["content"]


def test_a_local_model_gets_a_limit_and_a_clear_error(fake_openai, monkeypatch, capsys):
    fake_openai.replies["primary"] = fake_openai.replies["backup"] = 500
    monkeypatch.setattr("core.llm._is_local", lambda service=None: True)
    monkeypatch.setattr("openai._base_client.BaseClient._calculate_retry_timeout", lambda *a: 0)
    with pytest.raises(LLMError, match="free memory"):
        chat("a", "b", local_limit=300)
    assert fake_openai.requests[0]["max_tokens"] == 300


def test_a_model_that_cannot_think_or_only_thinks(monkeypatch):
    """Ollama may refuse the option, and a model can use its whole limit on thoughts."""
    import httpx
    import openai

    asked = []

    class Completions:
        def create(self, **options):
            asked.append(options)
            if options["model"] == "old" and "reasoning_effort" in options:
                request = httpx.Request("POST", "http://localhost")
                answer = httpx.Response(400, request=request)
                raise openai.BadRequestError(
                    "old does not support thinking", response=answer, body=None
                )
            text, reason = ("yes", "stop") if options["model"] == "old" else ("", "length")
            message = SimpleNamespace(content=text)
            return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=reason)])

    class Client:
        chat = SimpleNamespace(completions=Completions())

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(llm, "_client", lambda service=None: Client())
    local = llm.Service("http://localhost:11434/v1", "", "old")
    assert llm.chat("", "b", service=local) == "yes"
    assert [("reasoning_effort" in options) for options in asked] == [True, False]
    assert [message["role"] for message in asked[1]["messages"]] == ["user"]
    with pytest.raises(LLMError, match="room for thinking"):
        llm.chat("a", "b", service=local._replace(model="new"))


def test_a_text_that_is_too_long_for_a_local_model_is_explained(monkeypatch):
    import httpx
    import openai

    answer = httpx.Response(400, request=httpx.Request("POST", "http://localhost"))
    problem = openai.BadRequestError(
        "exceeds the available context size", response=answer, body=None
    )
    local = llm.Service("http://localhost:11434/v1", "", "small")
    assert "OLLAMA_CONTEXT_LENGTH" in llm._explain(problem, "small", local)
    other = openai.BadRequestError("bad", response=answer, body=None)
    assert "HTTP 400" in llm._explain(other, "small", local)
