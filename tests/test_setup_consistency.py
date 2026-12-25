"""Setup files must agree with each other and with the code."""

import re
from pathlib import Path

from core.embeddings import EMBEDDING_MODEL
from core.llm import DEFAULT_BASE_URL, DEFAULT_MODEL

ROOT = Path(__file__).resolve().parent.parent


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def test_every_setup_path_uses_the_same_default_model():
    assert f"LLM_MODEL={DEFAULT_MODEL}\n" in read(".env.example")
    assert f"LLM_BASE_URL={DEFAULT_BASE_URL}\n" in read(".env.example")
    assert f"LLM_MODEL=${{LLM_MODEL:-{DEFAULT_MODEL}}}" in read("docker-compose.yml")
    assert "LLM_API_KEY=\n" in read(".env.example")


def test_every_setup_path_uses_the_same_search_model():
    assert f"EMBEDDING_MODEL={EMBEDDING_MODEL}\n" in read(".env.example")
    assert f'"pull", "{EMBEDDING_MODEL}"' in read("docker-compose.yml")
    assert f"ollama pull {EMBEDDING_MODEL}" in read("README.md")


def test_container_listens_inside_but_is_published_on_loopback_only():
    assert "HOST=0.0.0.0" in read("Dockerfile")
    ports = re.findall(r'- "([\d.:]+)"', read("docker-compose.yml"))
    assert ports and all(port.startswith("127.0.0.1:") for port in ports)


def test_secrets_stay_out_of_the_image():
    assert ".env" in read(".dockerignore").splitlines()
