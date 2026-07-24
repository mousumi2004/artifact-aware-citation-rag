"""Embedding index helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from artifact_rag.models import Chunk
from artifact_rag.paths import GOLD_DIR
from artifact_rag.retrieve import _text_vector
from artifact_rag.vector_store import VECTOR_DB_DIR
from artifact_rag.vector_store import upsert_chunk_vectors


DEFAULT_BI_ENCODER_MODEL = "Qwen/Qwen3-Embedding-0.6B"
EMBEDDING_BACKEND = "huggingface_sentence_transformers"
EMBEDDINGS_PATH = GOLD_DIR / "embeddings.npy"
CHUNK_IDS_PATH = GOLD_DIR / "chunk_ids.json"
EMBEDDING_CONFIG_PATH = GOLD_DIR / "embedding_config.json"

_SentenceTransformer: Any | None = None
_BI_ENCODER: Any | None = None


def build_embedding_index(
    chunks: list[Chunk],
    embeddings_path: Path = EMBEDDINGS_PATH,
    chunk_ids_path: Path = CHUNK_IDS_PATH,
    config_path: Path = EMBEDDING_CONFIG_PATH,
    vector_store_dir: Path = VECTOR_DB_DIR,
    batch_size: int | None = None,
    max_seq_length: int | None = None,
) -> bool:
    """Build the required Hugging Face Qwen3 bi-encoder embedding index."""

    if not chunks:
        return False

    encoder = _get_bi_encoder()
    if max_seq_length is not None and hasattr(encoder, "max_seq_length"):
        encoder.max_seq_length = max_seq_length
    texts = [chunk.embedding_text for chunk in chunks]
    encode_kwargs = {"normalize_embeddings": True, "convert_to_numpy": True}
    if batch_size is not None:
        encode_kwargs["batch_size"] = batch_size
    matrix = encoder.encode(texts, **encode_kwargs)
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != len(chunks):
        raise ValueError("Bi-encoder returned an invalid embedding matrix shape.")

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix = matrix / np.clip(norms, 1e-12, None)
    chunk_ids = [chunk.chunk_id for chunk in chunks]

    embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(embeddings_path, matrix)
    upsert_chunk_vectors(chunks, matrix, store_dir=vector_store_dir)
    chunk_ids_path.write_text(json.dumps(chunk_ids, indent=2), encoding="utf-8")
    config_path.write_text(
        json.dumps(
            {
                "backend": EMBEDDING_BACKEND,
                "model": DEFAULT_BI_ENCODER_MODEL,
                "dimensions": int(matrix.shape[1]),
                "chunk_count": len(chunk_ids),
                "batch_size": batch_size,
                "max_seq_length": max_seq_length,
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
    if not text.strip():
        return None
    encoder = _get_bi_encoder()
    vector = encoder.encode([text], normalize_embeddings=True, convert_to_numpy=True)[0]
    array = np.asarray(vector, dtype=np.float32)
    norm = np.linalg.norm(array)
    if norm == 0:
        return None
    return array / norm


def _get_bi_encoder() -> Any:
    """Lazy-load the Hugging Face bi-encoder so imports stay fast in tests and UI startup."""

    global _BI_ENCODER, _SentenceTransformer
    if _BI_ENCODER is not None:
        return _BI_ENCODER
    if _SentenceTransformer is None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError(
                "The strict RAG pipeline requires sentence-transformers. "
                "Install project requirements before building the embedding index."
            ) from error
        _SentenceTransformer = SentenceTransformer
    _BI_ENCODER = _SentenceTransformer(DEFAULT_BI_ENCODER_MODEL)
    return _BI_ENCODER


def fallback_vector_signature(text: str) -> dict[str, int]:
    """Expose deterministic fallback vectors for diagnostics."""

    return dict(_text_vector(text))
