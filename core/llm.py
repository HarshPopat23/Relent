"""Relent AI - One place for every language model call."""

import base64
import os
import sys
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


def _is_local() -> bool:
    return urlsplit(LLM_BASE_URL).hostname in {"localhost", "127.0.0.1", "::1", "ollama"}


def check_llm() -> None:
    """Fail before slow work starts when the AI service is not set up."""
    if _is_local():
        return
    if not LLM_BASE_URL.startswith("https://"):
        raise LLMError("LLM_BASE_URL must start with https:// so your key stays private.")
    if not LLM_API_KEY:
        raise LLMError(
            "Set LLM_API_KEY in .env and restart Relent. "
            "To use a local model instead, see docs/CONFIGURATION.md."
        )


def _explain(exc: Exception, model: str) -> str:
    import openai

    if isinstance(exc, openai.APITimeoutError):
        return "The AI model took too long to answer. Try again."
    if isinstance(exc, openai.APIConnectionError):
        return f"Could not reach the AI service at {LLM_BASE_URL}. Check that it is available."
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
        if exc.status_code >= 500 and _is_local():
            # Only for the log on this computer: Ollama says what went wrong here.
            safe_print(f"⚠️ Ollama: {str(exc)[:500]}")
            return (
                "The local AI model stopped while it was working. Usually there is too little "
                "free memory. Close other programs, wait a minute and try again."
            )
        return reasons.get(exc.status_code, fallback)
    return "The AI service returned an unreadable answer."


def _client():
    from openai import OpenAI

    # A local Ollama ignores the key, but the SDK requires one.
    # The SDK retries rate limits, timeouts and server errors itself.
    return OpenAI(
        base_url=LLM_BASE_URL,
        api_key=LLM_API_KEY or "local",
        timeout=600 if _is_local() else 120,
        max_retries=3,
    )


def _service_options(model: str) -> dict:
    options = {}
    if "gpt-oss" in model:
        # These tasks need little reasoning, and reasoning tokens cost money.
        options["reasoning_effort"] = "low"
    elif "qwen3" in model and _is_local():
        # Local Qwen3 thinking models can spend the whole budget on reasoning and return empty content.
        options["reasoning_effort"] = "none"
    if urlsplit(LLM_BASE_URL).hostname == "openrouter.ai":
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
) -> str:
    """Send one system and one user message, and return the model's text.

    Pass json_schema to require JSON of that shape, and a JPEG as image to show it to the model.
    local_limit stops a small local model that repeats itself, after that many tokens.
    """
    import openai

    check_llm()
    options = {}
    if json_schema is not None:
        options["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "answer", "strict": True, "schema": json_schema},
        }

    if local_limit and _is_local():
        options["max_tokens"] = local_limit

    content = user
    if image is not None:
        data = base64.b64encode(image).decode("ascii")
        content = [
            {"type": "text", "text": user},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}},
        ]

    first_error = None
    with _client() as client:
        for model in dict.fromkeys(filter(None, (LLM_MODEL, LLM_FALLBACK_MODEL))):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": content},
                    ],
                    temperature=temperature,
                    **options,
                    **_service_options(model),
                )
                text = response.choices[0].message.content if response.choices else None
                if text and text.strip():
                    return text.strip()
                error = LLMError("The AI model returned an empty answer. Try again.")
            except openai.OpenAIError as exc:
                error = LLMError(_explain(exc, model))
                error.__cause__ = exc
            safe_print(f"⚠️ {model}: {error}")
            first_error = first_error or error
    raise first_error
