"""Citation validation and formatting."""

from __future__ import annotations

import re

from artifact_rag.models import Chunk, Evidence


def validate_citations(answer: dict, evidence: list[Evidence]) -> bool:
    """Validate model-provided evidence IDs against supplied evidence."""

    evidence_ids = {item.evidence_id for item in evidence}
    citations = answer.get("citations", [])
    cited_ids = {citation.get("evidence_id") for citation in citations}
    answer_text = answer.get("answer", "")
    inline_ids = set(re.findall(r"\[(E\d+)\]", answer_text))
    return cited_ids.issubset(evidence_ids) and inline_ids.issubset(evidence_ids)


def evidence_from_chunks(chunks: list[Chunk]) -> list[Evidence]:
    """Create stable evidence IDs for selected chunks."""

    evidence: list[Evidence] = []
    for index, chunk in enumerate(chunks, start=1):
        evidence.append(
            Evidence(
                evidence_id=f"E{index}",
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                page=chunk.pages[0] if chunk.pages else None,
                section_path=chunk.section_path,
                text=chunk.display_text,
            )
        )
    return evidence


def format_source(evidence: Evidence) -> str:
    """Format deterministic citation metadata for display."""

    section = " > ".join(evidence.section_path) if evidence.section_path else "Unsectioned"
    page = f"page {evidence.page}" if evidence.page is not None else "page unknown"
    return f"{evidence.doc_id} - {page} - {section}"
