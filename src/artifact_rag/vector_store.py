"""Local persistent vector database for diagram-style dense retrieval."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from artifact_rag.models import Chunk
from artifact_rag.paths import GOLD_DIR


VECTOR_DB_DIR = GOLD_DIR / "vector_db"
VECTOR_MATRIX_PATH = "vectors.npy"
VECTOR_IDS_PATH = "chunk_ids.json"
VECTOR_METADATA_PATH = "metadata.json"


def upsert_chunk_vectors(
    chunks: list[Chunk],
    vectors: np.ndarray,
    store_dir: Path = VECTOR_DB_DIR,
) -> None:
    """Persist chunk vectors and metadata in a local vector database directory."""

    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != len(chunks):
        raise ValueError("Vector count must match chunk count.")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix = matrix / np.clip(norms, 1e-12, None)

    store_dir.mkdir(parents=True, exist_ok=True)
    np.save(store_dir / VECTOR_MATRIX_PATH, matrix)
    (store_dir / VECTOR_IDS_PATH).write_text(
        json.dumps([chunk.chunk_id for chunk in chunks], indent=2),
        encoding="utf-8",
    )
    (store_dir / VECTOR_METADATA_PATH).write_text(
        json.dumps([_chunk_metadata(chunk) for chunk in chunks], indent=2),
        encoding="utf-8",
    )


def query_vector_store(
    query_vector: np.ndarray,
    store_dir: Path = VECTOR_DB_DIR,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Return nearest chunk IDs from the local vector database."""

    matrix_path = store_dir / VECTOR_MATRIX_PATH
    ids_path = store_dir / VECTOR_IDS_PATH
    metadata_path = store_dir / VECTOR_METADATA_PATH
    if not matrix_path.exists() or not ids_path.exists() or not metadata_path.exists():
        return []

    matrix = np.load(matrix_path)
    chunk_ids = json.loads(ids_path.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if matrix.shape[0] != len(chunk_ids) or len(chunk_ids) != len(metadata):
        return []

    vector = np.asarray(query_vector, dtype=np.float32)
    norm = np.linalg.norm(vector)
    if norm == 0:
        return []
    vector = vector / norm
    if matrix.shape[1] != vector.shape[0]:
        return []
    scores = matrix @ vector
    ranked = scores.argsort()[::-1][:limit]
    return [
        {
            "chunk_id": chunk_ids[int(index)],
            "score": float(scores[int(index)]),
            "metadata": metadata[int(index)],
        }
        for index in ranked
    ]


def _chunk_metadata(chunk: Chunk) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "doc_id": chunk.doc_id,
        "pages": chunk.pages,
        "section_path": chunk.section_path,
        "level": chunk.metadata.get("level"),
    }
