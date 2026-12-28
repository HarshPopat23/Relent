"""Relent AI - One place for every language model call."""

import base64
import os
import sys
from typing import NamedTuple
from urllib.parse import urlsplit

# Ensure UTF-8 output
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def safe_print(text: str = "") -> None:
    try:
        print(text)
    except Exception:
        try:
            encoding = sys.stdout.encoding or "utf-8"
            print(str(text).encode(encoding, errors="replace").decode(encoding, errors="replace"))
        except Exception:
            pass


# Any OpenAI-compatible service works. See docs/CONFIGURATION.md for Groq and local Ollama.
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "openai/gpt-oss-20b"

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "").strip() or DEFAULT_BASE_URL
LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "").strip() or DEFAULT_MODEL
# Optional second model on the same service, tried when the first fails.
LLM_FALLBACK_MODEL = os.getenv("LLM_FALLBACK_MODEL", "").strip()


class LLMError(Exception):
    """A model failure with a message that is safe to show the user."""


class Service(NamedTuple):
    """Another model than the one in LLM_MODEL, for one kind of request."""

    base_url: str
    api_key: str
    model: str
    # Let a local model think before it answers. Better, but many times slower.
    think: bool = False


def _is_local(service: Service | None = None) -> bool:
    return urlsplit(service.base_url if service else LLM_BASE_URL).hostname in {
        "localhost",
        "127.0.0.1",
        "::1",
        "ollama",
    }


def check_llm(service: Service | None = None) -> None:
    """Fail before slow work starts when the AI service is not set up."""
    if _is_local(service):
        return
    if service:
        if not service.base_url.startswith("https://"):
            raise LLMError("The address of the AI service must start with https://.")
        if not service.api_key:
            raise LLMError(f"Set the key for {service.model} in .env and restart Relent.")
        return
    if not LLM_BASE_URL.startswith("https://"):
        raise LLMError("LLM_BASE_URL must start with https:// so your key stays private.")
    if not LLM_API_KEY:
        raise LLMError(
            "Set LLM_API_KEY in .env and restart Relent. "
            "To use a local model instead, see docs/CONFIGURATION.md."
        )


def _explain(exc: Exception, model: str, service: Service | None = None) -> str:
    import openai

    if isinstance(exc, openai.APITimeoutError):
        return "The AI model took too long to answer. Try again."
    if isinstance(exc, openai.APIConnectionError):
        address = service.base_url if service else LLM_BASE_URL
        return f"Could not reach the AI service at {address}. Check that it is available."
    if isinstance(exc, openai.APIStatusError):
        reasons = {
            401: "The AI service rejected your key. Check LLM_API_KEY in .env.",
            402: "Your AI service account has no credit left.",
            403: "Your AI service account cannot use this model.",
            404: f"The AI model '{model}' is not available. Check LLM_MODEL in .env.",
            413: "This request is too large for your AI service plan.",
            429: "The AI service rate limit was reached. Wait a minute and try again.",
        }
        fallback = f"The AI service returned an error (HTTP {exc.status_code})."
        if exc.status_code == 400 and _is_local(service):
            # Only for the log on this computer: Ollama says what went wrong here.
            safe_print(f"⚠️ Ollama: {str(exc)[:500]}")
            if "context" in str(exc).lower():
                return (
                    "This text is too long for the local AI model. Set OLLAMA_CONTEXT_LENGTH=8192, "
                    "restart Ollama and try again."
                )
        if exc.status_code >= 500 and _is_local(service):
            # Only for the log on this computer: Ollama says what went wrong here.
            safe_print(f"⚠️ Ollama: {str(exc)[:500]}")
            return (
                "The local AI model stopped while it was working. Usually there is too little "
                "free memory. Close other programs, wait a minute and try again."
            )
        return reasons.get(exc.status_code, fallback)
    return "The AI service returned an unreadable answer."


def _client(service: Service | None = None):
    from openai import OpenAI

    # A local Ollama ignores the key, but the SDK requires one.
    # The SDK retries rate limits, timeouts and server errors itself.
    return OpenAI(
        base_url=service.base_url if service else LLM_BASE_URL,
        api_key=(service.api_key if service else LLM_API_KEY) or "local",
        timeout=600 if _is_local(service) else 120,
        max_retries=3,
    )


def _service_options(model: str, service: Service | None = None, effort: str = "low") -> dict:
    options = {}
    if "gpt-oss" in model:
        # These tasks need little reasoning, and reasoning tokens cost money.
        options["reasoning_effort"] = effort
    elif _is_local(service) and (service or "qwen3" in model):
        # Many local models think first. They can spend the whole limit on that and answer nothing.
        options["reasoning_effort"] = "medium" if service and service.think else "none"
    elif "qwen3" in model and service and urlsplit(service.base_url).hostname == "api.groq.com":
        options["reasoning_effort"] = effort
        # Its thoughts must not come between the words of the JSON answer.
        options["extra_body"] = {"reasoning_format": "hidden"}
    if urlsplit(service.base_url if service else LLM_BASE_URL).hostname == "openrouter.ai":
        # Use only providers that do not keep prompts and that support every option we send.
        options["extra_body"] = {
            "provider": {"data_collection": "deny", "require_parameters": True}
        }
    return options


def chat(
    system: str,
    user: str,
    *,
    temperature: float = 0.3,
    json_schema: dict | None = None,
    image: bytes | None = None,
    local_limit: int | None = None,
    service: Service | None = None,
    effort: str = "low",
) -> str:
    """Send one system and one user message, and return the model's text.

    Pass json_schema to require JSON of that shape, and a JPEG as image to show it to the model.
    local_limit stops a small local model that repeats itself, after that many tokens.
    service uses another model for this request. effort is for models that think first.
    """
    import openai

    check_llm(service)
    options = {}
    if json_schema is not None:
        options["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "answer", "strict": True, "schema": json_schema},
        }

    if local_limit and _is_local(service):
        options["max_tokens"] = local_limit

    content = user
    if image is not None:
        data = base64.b64encode(image).decode("ascii")
        content = [
            {"type": "text", "text": user},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}},
        ]

    first_error = None
    models = (service.model,) if service else (LLM_MODEL, LLM_FALLBACK_MODEL)
    with _client(service) as client:
        for model in dict.fromkeys(filter(None, models)):
            try:
                messages = [{"role": "system", "content": system}] if system else []
                messages.append({"role": "user", "content": content})
                asked = {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                    **options,
                    **_service_options(model, service, effort),
                }
                try:
                    response = client.chat.completions.create(**asked)
                except openai.BadRequestError as exc:
                    # Some local models cannot think, and then Ollama may refuse the option.
                    if "think" not in str(exc) or "reasoning_effort" not in asked:
                        raise
                    del asked["reasoning_effort"]
                    response = client.chat.completions.create(**asked)
                choice = response.choices[0] if response.choices else None
                text = choice.message.content if choice else None
                if text and text.strip():
                    return text.strip()
                error = LLMError(
                    "The AI model used all its room for thinking and gave no answer."
                    if choice and choice.finish_reason == "length"
                    else "The AI model returned an empty answer. Try again."
                )
            except openai.OpenAIError as exc:
                error = LLMError(_explain(exc, model, service))
                error.__cause__ = exc
            safe_print(f"⚠️ {model}: {error}")
            first_error = first_error or error
    raise first_error
