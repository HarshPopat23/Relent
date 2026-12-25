"""Setup files must agree with each other and with the code."""

import re
from pathlib import Path

from core.llm import DEFAULT_MODEL

ROOT = Path(__file__).resolve().parent.parent


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def test_every_setup_path_uses_the_same_default_model():
    assert re.search(r"^OLLAMA_MODEL=(.*)$", read(".env.example"), re.M).group(1) == DEFAULT_MODEL
    assert f"OLLAMA_MODEL=${{OLLAMA_MODEL:-{DEFAULT_MODEL}}}" in read("docker-compose.yml")
    for name in ("README.md", "CONTRIBUTING.md", "docs/TROUBLESHOOTING.md"):
        assert f"ollama pull {DEFAULT_MODEL}" in read(name), name


def test_container_listens_inside_but_is_published_on_loopback_only():
    assert "HOST=0.0.0.0" in read("Dockerfile")
    ports = re.findall(r'- "([\d.:]+)"', read("docker-compose.yml"))
    assert ports and all(port.startswith("127.0.0.1:") for port in ports)


def test_secrets_stay_out_of_the_image():
    assert ".env" in read(".dockerignore").splitlines()
