"""Relent AI - One place for every language model call."""

import os
import sys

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


# Small enough for most laptops. Larger models are listed in docs/CONFIGURATION.md.
DEFAULT_MODEL = "qwen2.5:3b-instruct"
PRIMARY_MODEL = os.getenv("OLLAMA_MODEL", DEFAULT_MODEL)
# Optional second model, tried when the primary fails. Empty means no fallback.
FALLBACK_MODEL = os.getenv("OLLAMA_FALLBACK_MODEL", "")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")


class LLMError(Exception):
    """A model failure with a message that is safe to show the user."""


def _explain(exc: Exception, model: str) -> str:
    import openai

    if isinstance(exc, openai.APITimeoutError):
        return "The AI model took too long to answer. Try again."
    if isinstance(exc, openai.APIConnectionError):
        return f"Could not reach the AI service at {OLLAMA_BASE_URL}. Check that Ollama is running."
    if isinstance(exc, openai.NotFoundError):
        return f"The AI model '{model}' was not found. Run: ollama pull {model}"
    if isinstance(exc, openai.APIStatusError):
        return f"The AI service returned an error (HTTP {exc.status_code})."
    return "The AI service returned an unreadable answer."


def _client():
    from openai import OpenAI

    # Ollama ignores the key, but the SDK requires one.
    return OpenAI(base_url=OLLAMA_BASE_URL.rstrip("/") + "/v1", api_key="ollama", timeout=600)


def chat(
    system: str, user: str, *, temperature: float = 0.3, json_schema: dict | None = None
) -> str:
    """Send one system and one user message, and return the model's text.

    Pass json_schema to require JSON of that shape.
    """
    import openai

    options = {}
    if json_schema is not None:
        options["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "answer", "strict": True, "schema": json_schema},
        }

    first_error = None
    with _client() as client:
        for model in dict.fromkeys(filter(None, (PRIMARY_MODEL, FALLBACK_MODEL))):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    temperature=temperature,
                    **options,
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
