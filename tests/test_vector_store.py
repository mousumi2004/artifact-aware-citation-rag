from pathlib import Path

import numpy as np

from artifact_rag.models import Chunk
from artifact_rag.vector_store import query_vector_store, upsert_chunk_vectors


def make_chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id="doc_vector",
        parent_id=None,
        artifact_ids=[],
        pages=[1],
        section_path=["Vector"],
        display_text=text,
        search_text=text,
        embedding_text=text,
        metadata={"level": "child"},
    )


def test_vector_store_persists_and_queries_by_cosine_similarity(tmp_path: Path) -> None:
    store_dir = tmp_path / "vector_db"
    chunks = [
        make_chunk("chunk_leave", "Leave policy"),
        make_chunk("chunk_refund", "Refund policy"),
    ]
    vectors = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    upsert_chunk_vectors(chunks, vectors, store_dir=store_dir)
    results = query_vector_store(
        np.asarray([0.9, 0.1], dtype=np.float32),
        store_dir=store_dir,
        limit=2,
    )

    assert [result["chunk_id"] for result in results] == ["chunk_leave", "chunk_refund"]
    assert results[0]["score"] > results[1]["score"]
    assert results[0]["metadata"]["doc_id"] == "doc_vector"


def test_vector_store_ignores_dimension_mismatch(tmp_path: Path) -> None:
    store_dir = tmp_path / "vector_db"
    chunks = [make_chunk("chunk_leave", "Leave policy")]
    upsert_chunk_vectors(chunks, np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32), store_dir=store_dir)

    results = query_vector_store(np.asarray([1.0, 0.0], dtype=np.float32), store_dir=store_dir)

    assert results == []
