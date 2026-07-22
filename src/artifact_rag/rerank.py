"""Reranking adapters."""

from __future__ import annotations

from collections import Counter
from typing import Any

from artifact_rag.models import Chunk
from artifact_rag.retrieve import _tokens


DEFAULT_CROSS_ENCODER_MODEL = "Qwen/Qwen3-Reranker-0.6B"
_CrossEncoder: Any | None = None
_CROSS_ENCODER: Any | None = None


def rerank(query: str, candidates: list[Chunk], limit: int = 5) -> list[Chunk]:
    """Rerank candidate chunks using the Qwen3 cross-encoder reranker."""

    model_ranked = _try_cross_encoder_rerank(query, candidates, limit)
    if model_ranked:
        return model_ranked

    query_terms = Counter(_tokens(query))
    if not query_terms:
        return candidates[:limit]

    scored = [(_rerank_score(query, query_terms, chunk), index, chunk) for index, chunk in enumerate(candidates)]
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [chunk for _, _, chunk in scored[:limit]]


def _try_cross_encoder_rerank(query: str, candidates: list[Chunk], limit: int) -> list[Chunk]:
    if not candidates:
        return []
    try:
        model = _get_cross_encoder()
        scores = model.predict([(query, chunk.embedding_text) for chunk in candidates])
    except Exception:
        return []
    scored = [
        (float(score), index, chunk)
        for index, (score, chunk) in enumerate(zip(scores, candidates))
    ]
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [chunk for _, _, chunk in scored[:limit]]


def _get_cross_encoder() -> Any:
    global _CROSS_ENCODER, _CrossEncoder
    if _CROSS_ENCODER is not None:
        return _CROSS_ENCODER
    if _CrossEncoder is None:
        from sentence_transformers import CrossEncoder

        _CrossEncoder = CrossEncoder
    _CROSS_ENCODER = _CrossEncoder(DEFAULT_CROSS_ENCODER_MODEL)
    return _CROSS_ENCODER


def _rerank_score(query: str, query_terms: Counter[str], chunk: Chunk) -> float:
    chunk_terms = Counter(_tokens(chunk.embedding_text))
    overlap = sum(min(count, chunk_terms.get(term, 0)) for term, count in query_terms.items())
    coverage = overlap / max(sum(query_terms.values()), 1)

    query_lower = query.lower().strip()
    phrase_bonus = 0.25 if query_lower and query_lower in chunk.embedding_text.lower() else 0.0
    page_bonus = 0.05 if chunk.pages else 0.0
    length_penalty = min(len(chunk.display_text.split()) / 1000.0, 0.2)
    return coverage + phrase_bonus + page_bonus - length_penalty
