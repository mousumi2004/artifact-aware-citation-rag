"""Evaluation helpers for retrieval and citation quality."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from artifact_rag.citations import evidence_from_chunks, validate_citations
from artifact_rag.generate import generate_answer
from artifact_rag.rerank import rerank
from artifact_rag.retrieve import hybrid_search


def recall_at_k(expected_ids: set[str], retrieved_ids: list[str], k: int) -> float:
    """Compute Recall@K for a single query."""

    if not expected_ids:
        return 0.0
    return len(expected_ids.intersection(retrieved_ids[:k])) / len(expected_ids)


def mrr_at_k(expected_ids: set[str], retrieved_ids: list[str], k: int) -> float:
    """Compute reciprocal rank for a single query."""

    for index, chunk_id in enumerate(retrieved_ids[:k], start=1):
        if chunk_id in expected_ids:
            return 1.0 / index
    return 0.0


def run_evaluation(dataset_path: Path, db_path: Path, limit: int = 10) -> dict[str, Any]:
    """Run retrieval and citation evaluation for a labelled JSON dataset."""

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for item in dataset:
        query = item["query"]
        expected_ids = set(item.get("expected_chunk_ids", []))
        results = hybrid_search(query, db_path=db_path, limit=limit)
        retrieved_ids = [result.chunk.chunk_id for result in results]
        selected_chunks = rerank(query, [result.chunk for result in results], limit=5)
        evidence = evidence_from_chunks(selected_chunks)
        answer = generate_answer(query, evidence)

        rows.append(
            {
                "id": item.get("id"),
                "type": item.get("type"),
                "query": query,
                "recall_at_5": recall_at_k(expected_ids, retrieved_ids, 5),
                "mrr_at_10": mrr_at_k(expected_ids, retrieved_ids, 10),
                "citation_valid": validate_citations(answer, evidence),
                "refused": bool(answer.get("insufficient_evidence")),
            }
        )

    return {
        "count": len(rows),
        "recall_at_5": _mean(row["recall_at_5"] for row in rows),
        "mrr_at_10": _mean(row["mrr_at_10"] for row in rows),
        "citation_precision": _mean(1.0 if row["citation_valid"] else 0.0 for row in rows),
        "rows": rows,
    }


def _mean(values) -> float:
    values = list(values)
    if not values:
        return 0.0
    return sum(values) / len(values)
