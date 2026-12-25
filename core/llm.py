"""Relent AI - Centralized LLM & Reasoning Engine.

Primary Reasoning & Tone-Matching LLM: Qwen2.5-72B (4-bit quantized)
Hindi-Specialized & Failover Fallback: Sarvam-M
"""

import os
import sys
from typing import Any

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


# Primary: Qwen2.5-72B (4-bit quantized for efficient high-reasoning and tone-matching)
PRIMARY_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")
# Fallback: Sarvam-M (Hindi & Indic language specialized foundation model)
FALLBACK_MODEL = os.getenv("OLLAMA_FALLBACK_MODEL", os.getenv("SARVAM_MODEL", "sarvam-m"))
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# Set of Indic / Hindi language identifiers for routing
INDIC_LANGUAGES = {
    "hindi",
    "hinglish",
    "indic",
    "bengali",
    "marathi",
    "telugu",
    "tamil",
    "gujarati",
    "kannada",
    "malayalam",
    "odia",
    "punjabi",
}


def is_indic_language(lang: str | None) -> bool:
    """Check if the provided language string corresponds to Hindi / Indic languages."""
    if not lang:
        return False
    return lang.strip().lower() in INDIC_LANGUAGES


def create_ollama_instance(
    model_name: str,
    temperature: float = 0.3,
    format: str | None = None,
    base_url: str | None = None,
    **extra_kwargs: Any,
) -> Any:
    """Create a LangChain ChatOllama instance with GPU auto-detection."""
    from langchain_ollama import ChatOllama

    kwargs = {
        "model": model_name,
        "base_url": base_url or OLLAMA_BASE_URL,
        "temperature": temperature,
        "reasoning": os.getenv("OLLAMA_REASONING", "false").lower() == "true",
    }
    if format:
        kwargs["format"] = format

    num_gpu = os.getenv("OLLAMA_NUM_GPU")
    if num_gpu is not None and num_gpu != "":
        try:
            kwargs["num_gpu"] = int(num_gpu)
        except ValueError:
            pass

    kwargs.update(extra_kwargs)
    return ChatOllama(**kwargs)


def get_llm(
    model: str | None = None,
    fallback_model: str | None = None,
    language: str | None = None,
    temperature: float = 0.3,
    format: str | None = None,
    enable_fallback: bool = True,
    **kwargs: Any,
) -> Any:
    """Instantiate the primary reasoning & tone-matching LLM (Qwen2.5-72B 4-bit)
    with intelligent routing / fallback to Sarvam-M (Hindi-specialized).
    """
    primary_name = model or os.getenv("OLLAMA_MODEL", PRIMARY_MODEL)
    fallback_name = fallback_model or os.getenv(
        "OLLAMA_FALLBACK_MODEL", os.getenv("SARVAM_MODEL", FALLBACK_MODEL)
    )

    prefer_hindi = is_indic_language(language)

    if not enable_fallback or not fallback_name or fallback_name == primary_name:
        return create_ollama_instance(
            model_name=primary_name,
            temperature=temperature,
            format=format,
            **kwargs,
        )

    first, second = (fallback_name, primary_name) if prefer_hindi else (primary_name, fallback_name)
    options = {"temperature": temperature, "format": format, **kwargs}
    return create_ollama_instance(first, **options).with_fallbacks(
        [create_ollama_instance(second, **options)]
    )
