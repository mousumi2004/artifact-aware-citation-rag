"""BM25, dense retrieval, fusion, and expansion."""

from __future__ import annotations

import math
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from artifact_rag.models import Chunk, SearchResult
from artifact_rag.storage import DEFAULT_DB_PATH, initialize_database, load_chunks


TOKEN_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]*")
RRF_K = 60


def rebuild_fts_index(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Rebuild the SQLite FTS5 index from child chunks."""

    initialize_database(db_path)
    chunks = load_chunks(db_path=db_path, level="child")
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts
            USING fts5(chunk_id UNINDEXED, search_text, embedding_text)
            """
        )
        connection.execute("DELETE FROM chunk_fts")
        connection.executemany(
            """
            INSERT INTO chunk_fts (chunk_id, search_text, embedding_text)
            VALUES (?, ?, ?)
            """,
            [(chunk.chunk_id, chunk.search_text, chunk.embedding_text) for chunk in chunks],
        )


def bm25_search(query: str, db_path: Path = DEFAULT_DB_PATH, limit: int = 20) -> list[SearchResult]:
    """Run SQLite FTS5 BM25 over child chunks."""

    fts_query = _fts_query(query)
    if not fts_query:
        return []

    chunk_map = {chunk.chunk_id: chunk for chunk in load_chunks(db_path=db_path, level="child")}
    if not chunk_map:
        return []

    _ensure_fts_index(db_path)
    with sqlite3.connect(db_path) as connection:
        rows = connection.execute(
            """
            SELECT chunk_id, bm25(chunk_fts) AS score
            FROM chunk_fts
            WHERE chunk_fts MATCH ?
            ORDER BY score
            LIMIT ?
            """,
            (fts_query, limit),
        ).fetchall()

    results: list[SearchResult] = []
    for rank, (chunk_id, score) in enumerate(rows, start=1):
        chunk = chunk_map.get(chunk_id)
        if chunk is not None:
            results.append(SearchResult(chunk=chunk, score=float(score), bm25_rank=rank))
    return results


def dense_search(query: str, db_path: Path = DEFAULT_DB_PATH, limit: int = 20) -> list[SearchResult]:
    """Run dense retrieval with optional Qwen/Ollama embeddings.

    If an embedding index exists and Ollama can embed the query, use exact
    cosine search over the NumPy matrix. Otherwise use a deterministic local
    token-vector fallback.
    """

    neural_results = _neural_dense_search(query, db_path=db_path, limit=limit)
    if neural_results:
        return neural_results

    query_vector = _text_vector(query)
    if not query_vector:
        return []

    scored: list[tuple[Chunk, float]] = []
    for chunk in load_chunks(db_path=db_path, level="child"):
        score = _cosine(query_vector, _text_vector(chunk.embedding_text))
        if score > 0:
            scored.append((chunk, score))

    scored.sort(key=lambda item: item[1], reverse=True)
    return [
        SearchResult(chunk=chunk, score=score, dense_rank=rank)
        for rank, (chunk, score) in enumerate(scored[:limit], start=1)
    ]


def _neural_dense_search(query: str, db_path: Path, limit: int) -> list[SearchResult]:
    try:
        from artifact_rag.embeddings import load_embedding_index, query_embedding
    except Exception:
        return []

    index = load_embedding_index()
    if index is None:
        return []
    matrix, chunk_ids = index
    chunk_map = {chunk.chunk_id: chunk for chunk in load_chunks(db_path=db_path, level="child")}
    if not set(chunk_ids).intersection(chunk_map):
        return []
    query_vector = query_embedding(query)
    if query_vector is None:
        return []

    try:
        from artifact_rag.vector_store import query_vector_store
    except Exception:
        vector_db_results = []
    else:
        vector_db_results = query_vector_store(query_vector, limit=limit)
    if vector_db_results:
        results: list[SearchResult] = []
        for rank, item in enumerate(vector_db_results, start=1):
            chunk = chunk_map.get(item["chunk_id"])
            if chunk is not None:
                results.append(
                    SearchResult(chunk=chunk, score=float(item["score"]), dense_rank=rank)
                )
        if results:
            return results

    if matrix.shape[0] != len(chunk_ids):
        return []
    scores = matrix @ query_vector
    ranked_indexes = scores.argsort()[::-1][:limit]
    results: list[SearchResult] = []
    for rank, index_value in enumerate(ranked_indexes, start=1):
        chunk_id = chunk_ids[int(index_value)]
        chunk = chunk_map.get(chunk_id)
        if chunk is not None:
            results.append(
                SearchResult(chunk=chunk, score=float(scores[int(index_value)]), dense_rank=rank)
            )
    return results


def hybrid_search(query: str, db_path: Path = DEFAULT_DB_PATH, limit: int = 10) -> list[SearchResult]:
    """Search with BM25 + dense fallback and fuse using Reciprocal Rank Fusion."""

    bm25_results = bm25_search(query, db_path=db_path, limit=max(limit * 2, 20))
    dense_results = dense_search(query, db_path=db_path, limit=max(limit * 2, 20))

    chunks: dict[str, Chunk] = {}
    ranks: dict[str, dict[str, int]] = defaultdict(dict)
    scores: defaultdict[str, float] = defaultdict(float)

    for result in bm25_results:
        chunk_id = result.chunk.chunk_id
        chunks[chunk_id] = result.chunk
        ranks[chunk_id]["bm25"] = result.bm25_rank or 0
        scores[chunk_id] += 1.0 / (RRF_K + (result.bm25_rank or 0))

    for result in dense_results:
        chunk_id = result.chunk.chunk_id
        chunks[chunk_id] = result.chunk
        ranks[chunk_id]["dense"] = result.dense_rank or 0
        scores[chunk_id] += 1.0 / (RRF_K + (result.dense_rank or 0))

    fused = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    results: list[SearchResult] = []
    for rrf_rank, (chunk_id, score) in enumerate(fused[:limit], start=1):
        results.append(
            SearchResult(
                chunk=chunks[chunk_id],
                score=score,
                bm25_rank=ranks[chunk_id].get("bm25"),
                dense_rank=ranks[chunk_id].get("dense"),
                rrf_rank=rrf_rank,
            )
        )
    return results


def search(query: str, limit: int = 10) -> list[Chunk]:
    """Return chunks from hybrid search."""

    return [result.chunk for result in hybrid_search(query, limit=limit)]


def _ensure_fts_index(db_path: Path) -> None:
    with sqlite3.connect(db_path) as connection:
        exists = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'chunk_fts'"
        ).fetchone()
    if not exists:
        rebuild_fts_index(db_path)


def _fts_query(query: str) -> str:
    tokens = _tokens(query)
    return " OR ".join(f'"{token}"' for token in tokens)


def _tokens(text: str) -> list[str]:
    return [match.group(0).lower() for match in TOKEN_PATTERN.finditer(text)]


def _text_vector(text: str) -> Counter[str]:
    return Counter(_tokens(text))


def _cosine(left: Counter[str], right: Counter[str]) -> float:
    if not left or not right:
        return 0.0
    dot = sum(left[token] * right[token] for token in left.keys() & right.keys())
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)
