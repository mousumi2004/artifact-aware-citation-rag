"""Reranking adapters."""

from __future__ import annotations

from collections import Counter

from artifact_rag.models import Chunk
from artifact_rag.retrieve import _tokens


def rerank(query: str, candidates: list[Chunk], limit: int = 5) -> list[Chunk]:
    """Rerank candidate chunks with a deterministic local scorer.

    This is the MVP fallback for Qwen3-Reranker-0.6B. It prefers chunks
    with direct query-token overlap, exact phrase overlap, and concise evidence.
    """

    query_terms = Counter(_tokens(query))
    if not query_terms:
        return candidates[:limit]

    scored = [(_rerank_score(query, query_terms, chunk), index, chunk) for index, chunk in enumerate(candidates)]
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [chunk for _, _, chunk in scored[:limit]]


def _rerank_score(query: str, query_terms: Counter[str], chunk: Chunk) -> float:
    chunk_terms = Counter(_tokens(chunk.embedding_text))
    overlap = sum(min(count, chunk_terms.get(term, 0)) for term, count in query_terms.items())
    coverage = overlap / max(sum(query_terms.values()), 1)

    query_lower = query.lower().strip()
    phrase_bonus = 0.25 if query_lower and query_lower in chunk.embedding_text.lower() else 0.0
    page_bonus = 0.05 if chunk.pages else 0.0
    length_penalty = min(len(chunk.display_text.split()) / 1000.0, 0.2)
    return coverage + phrase_bonus + page_bonus - length_penalty
