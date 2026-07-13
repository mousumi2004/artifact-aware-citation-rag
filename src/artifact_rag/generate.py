"""Grounded answer generation."""

from __future__ import annotations

import os

from artifact_rag.citations import validate_citations
from artifact_rag.models import Evidence
from artifact_rag.ollama_client import generate_text
from artifact_rag.retrieve import _tokens


def generate_answer(query: str, evidence: list[Evidence]) -> dict:
    """Generate a citation-grounded extractive answer.

    This MVP composer does not invent facts. It selects the strongest evidence
    sentence and cites it. A local LLM can replace this later behind the same
    output contract.
    """

    if not evidence:
        return {
            "answer": "I do not have enough evidence in the uploaded PDFs to answer that.",
            "citations": [],
            "insufficient_evidence": True,
        }

    if os.getenv("ARTIFACT_RAG_USE_OLLAMA_GENERATION") == "1":
        model_answer = _try_model_answer(query, evidence)
        if model_answer and validate_citations(model_answer, evidence):
            return model_answer

    ranked_sentences = _rank_evidence_sentences(query, evidence)
    if not ranked_sentences or ranked_sentences[0][0] <= 0:
        return {
            "answer": "I do not have enough evidence in the uploaded PDFs to answer that.",
            "citations": [],
            "insufficient_evidence": True,
        }

    selected = ranked_sentences[: min(3, len(ranked_sentences))]
    answer_parts = [f"{sentence} [{item.evidence_id}]" for _, item, sentence in selected]
    citations = [
        {
            "evidence_id": item.evidence_id,
            "claim": sentence,
        }
        for _, item, sentence in selected
    ]
    answer = {
        "answer": " ".join(answer_parts),
        "citations": citations,
        "insufficient_evidence": False,
    }
    if not validate_citations(answer, evidence):
        return {
            "answer": "I found possible evidence, but citation validation failed.",
            "citations": [],
            "insufficient_evidence": True,
        }
    return answer


def _try_model_answer(query: str, evidence: list[Evidence]) -> dict | None:
    evidence_text = "\n\n".join(
        f"[{item.evidence_id}]\nDocument: {item.doc_id}\nPage: {item.page}\nText: {item.text}"
        for item in evidence
    )
    prompt = f"""Answer the query using only the evidence below.
Every factual sentence must cite evidence IDs like [E1].
If the evidence is insufficient, answer exactly: INSUFFICIENT_EVIDENCE

Query:
{query}

Evidence:
{evidence_text}

Answer:
"""
    text = generate_text(prompt)
    if not text:
        return None
    stripped = text.strip()
    if "INSUFFICIENT_EVIDENCE" in stripped.upper():
        return {
            "answer": "I do not have enough evidence in the uploaded PDFs to answer that.",
            "citations": [],
            "insufficient_evidence": True,
        }

    citations = []
    for item in evidence:
        if f"[{item.evidence_id}]" in stripped:
            citations.append({"evidence_id": item.evidence_id, "claim": stripped})
    return {
        "answer": stripped,
        "citations": citations,
        "insufficient_evidence": not citations,
    }


def _rank_evidence_sentences(query: str, evidence: list[Evidence]) -> list[tuple[float, Evidence, str]]:
    query_terms = set(_tokens(query))
    ranked: list[tuple[float, Evidence, str]] = []
    for item in evidence:
        for sentence in _sentences(item.text):
            sentence_terms = set(_tokens(sentence))
            overlap = len(query_terms & sentence_terms)
            if overlap == 0:
                continue
            score = overlap / max(len(query_terms), 1)
            ranked.append((score, item, sentence))
    ranked.sort(key=lambda value: value[0], reverse=True)
    return ranked


def _sentences(text: str) -> list[str]:
    normalized = " ".join(text.split())
    if not normalized:
        return []
    parts = []
    start = 0
    for index, character in enumerate(normalized):
        if character in ".!?":
            sentence = normalized[start : index + 1].strip()
            if sentence:
                parts.append(sentence)
            start = index + 1
    tail = normalized[start:].strip()
    if tail:
        parts.append(tail)
    return parts
