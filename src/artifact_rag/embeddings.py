"""Embedding index helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from artifact_rag.models import Chunk
from artifact_rag.ollama_client import embed_text
from artifact_rag.paths import GOLD_DIR
from artifact_rag.retrieve import _text_vector


EMBEDDINGS_PATH = GOLD_DIR / "embeddings.npy"
CHUNK_IDS_PATH = GOLD_DIR / "chunk_ids.json"
EMBEDDING_CONFIG_PATH = GOLD_DIR / "embedding_config.json"


def build_embedding_index(
    chunks: list[Chunk],
    embeddings_path: Path = EMBEDDINGS_PATH,
    chunk_ids_path: Path = CHUNK_IDS_PATH,
    config_path: Path = EMBEDDING_CONFIG_PATH,
) -> bool:
    """Build a Qwen/Ollama embedding index if Ollama is available."""

    vectors: list[list[float]] = []
    chunk_ids: list[str] = []
    for chunk in chunks:
        vector = embed_text(chunk.embedding_text)
        if vector is None:
            return False
        vectors.append(vector)
        chunk_ids.append(chunk.chunk_id)

    if not vectors:
        return False

    matrix = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix = matrix / np.clip(norms, 1e-12, None)

    embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(embeddings_path, matrix)
    chunk_ids_path.write_text(json.dumps(chunk_ids, indent=2), encoding="utf-8")
    config_path.write_text(
        json.dumps(
            {
                "model": "qwen3-embedding:0.6b",
                "dimensions": int(matrix.shape[1]),
                "chunk_count": len(chunk_ids),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return True


def load_embedding_index(
    embeddings_path: Path = EMBEDDINGS_PATH,
    chunk_ids_path: Path = CHUNK_IDS_PATH,
) -> tuple[np.ndarray, list[str]] | None:
    if not embeddings_path.exists() or not chunk_ids_path.exists():
        return None
    matrix = np.load(embeddings_path)
    chunk_ids = json.loads(chunk_ids_path.read_text(encoding="utf-8"))
    return matrix, chunk_ids


def query_embedding(text: str) -> np.ndarray | None:
    vector = embed_text(text)
    if vector is None:
        return None
    array = np.asarray(vector, dtype=np.float32)
    norm = np.linalg.norm(array)
    if norm == 0:
        return None
    return array / norm


def fallback_vector_signature(text: str) -> dict[str, int]:
    """Expose deterministic fallback vectors for diagnostics."""

    return dict(_text_vector(text))
