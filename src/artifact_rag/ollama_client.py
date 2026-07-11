"""Optional Ollama client for local embeddings and answer generation."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any


OLLAMA_URL = "http://localhost:11434"
EMBEDDING_MODEL = "qwen3-embedding:0.6b"
GENERATION_MODEL = "qwen3.5:2b"


def is_ollama_available(base_url: str = OLLAMA_URL) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=2) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError):
        return False


def embed_text(
    text: str,
    model: str = EMBEDDING_MODEL,
    base_url: str = OLLAMA_URL,
) -> list[float] | None:
    """Return an Ollama embedding, or None if unavailable."""

    payload = json.dumps({"model": model, "input": text}).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url}/api/embed",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None

    embeddings = data.get("embeddings")
    if isinstance(embeddings, list) and embeddings:
        return [float(value) for value in embeddings[0]]
    embedding = data.get("embedding")
    if isinstance(embedding, list):
        return [float(value) for value in embedding]
    return None


def generate_text(
    prompt: str,
    model: str = GENERATION_MODEL,
    base_url: str = OLLAMA_URL,
) -> str | None:
    """Generate text with Ollama, or None if unavailable."""

    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.1, "num_ctx": 8192},
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            data: dict[str, Any] = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None
    response_text = data.get("response")
    return response_text if isinstance(response_text, str) else None

