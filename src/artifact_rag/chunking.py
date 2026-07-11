"""Structure-aware hierarchical chunking."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from itertools import groupby

from artifact_rag.models import Artifact, Chunk


CHUNKER_VERSION = "hierarchical-v1"
DEFAULT_CHILD_TARGET_WORDS = 90
DEFAULT_CHILD_MAX_WORDS = 130


def build_chunks(
    artifacts: list[Artifact],
    child_target_words: int = DEFAULT_CHILD_TARGET_WORDS,
    child_max_words: int = DEFAULT_CHILD_MAX_WORDS,
) -> list[Chunk]:
    """Build deterministic parent and child chunks from ordered artifacts."""

    ordered = sorted(artifacts, key=lambda item: (item.doc_id, item.section_path, item.page, item.order))
    chunks: list[Chunk] = []

    for (doc_id, section_key), section_artifacts_iter in groupby(
        ordered, key=lambda item: (item.doc_id, tuple(item.section_path))
    ):
        section_artifacts = [
            item
            for item in section_artifacts_iter
            if item.clean_content.strip() and item.type.value in {"text", "table", "image", "link"}
        ]
        if not section_artifacts:
            continue

        section_path = list(section_key)
        parent_id = _chunk_id(doc_id, [item.artifact_id for item in section_artifacts], "parent")
        parent_text = _join_display_text(section_artifacts)
        parent_pages = _unique_pages(section_artifacts)
        parent_types = _artifact_types(section_artifacts)
        breadcrumb = _breadcrumb(doc_id, section_path, parent_pages, parent_types)

        chunks.append(
            Chunk(
                chunk_id=parent_id,
                doc_id=doc_id,
                parent_id=None,
                artifact_ids=[item.artifact_id for item in section_artifacts],
                pages=parent_pages,
                section_path=section_path,
                display_text=parent_text,
                search_text=_join_search_text(section_artifacts),
                embedding_text=f"{breadcrumb}\n\n{parent_text}",
                metadata={
                    "chunker_version": CHUNKER_VERSION,
                    "level": "parent",
                    "artifact_types": parent_types,
                },
            )
        )

        for child_artifacts in _group_child_artifacts(
            section_artifacts,
            target_words=child_target_words,
            max_words=child_max_words,
        ):
            child_pages = _unique_pages(child_artifacts)
            child_types = _artifact_types(child_artifacts)
            child_text = _join_display_text(child_artifacts)
            child_breadcrumb = _breadcrumb(doc_id, section_path, child_pages, child_types)
            chunks.append(
                Chunk(
                    chunk_id=_chunk_id(doc_id, [item.artifact_id for item in child_artifacts], "child"),
                    doc_id=doc_id,
                    parent_id=parent_id,
                    artifact_ids=[item.artifact_id for item in child_artifacts],
                    pages=child_pages,
                    section_path=section_path,
                    display_text=child_text,
                    search_text=_join_search_text(child_artifacts),
                    embedding_text=f"{child_breadcrumb}\n\n{child_text}",
                    metadata={
                        "chunker_version": CHUNKER_VERSION,
                        "level": "child",
                        "artifact_types": child_types,
                    },
                )
            )

    return chunks


def child_chunks(chunks: list[Chunk]) -> list[Chunk]:
    """Return only retrievable child chunks."""

    return [chunk for chunk in chunks if chunk.metadata.get("level") == "child"]


def parent_chunks(chunks: list[Chunk]) -> list[Chunk]:
    """Return only context parent chunks."""

    return [chunk for chunk in chunks if chunk.metadata.get("level") == "parent"]


def _group_child_artifacts(
    artifacts: list[Artifact],
    target_words: int,
    max_words: int,
) -> list[list[Artifact]]:
    groups: list[list[Artifact]] = []
    current: list[Artifact] = []
    current_words = 0

    for artifact in artifacts:
        artifact_words = _word_count(artifact.clean_content)
        if current and current_words >= target_words:
            groups.append(current)
            current = []
            current_words = 0
        elif current and current_words + artifact_words > max_words:
            groups.append(current)
            current = []
            current_words = 0

        current.append(artifact)
        current_words += artifact_words

    if current:
        groups.append(current)
    return groups


def _join_display_text(artifacts: list[Artifact]) -> str:
    return "\n\n".join(item.clean_content for item in artifacts if item.clean_content.strip())


def _join_search_text(artifacts: list[Artifact]) -> str:
    parts: list[str] = []
    for artifact in artifacts:
        parts.append(artifact.clean_content)
        if artifact.type.value == "link":
            parts.append(artifact.metadata.get("target_type", ""))
    return "\n".join(part for part in parts if part)


def _breadcrumb(doc_id: str, section_path: list[str], pages: list[int], artifact_types: list[str]) -> str:
    section = " > ".join(section_path) if section_path else "Unsectioned"
    page_text = _page_range(pages)
    return (
        f"Document: {doc_id}\n"
        f"Section: {section}\n"
        f"Pages: {page_text}\n"
        f"Artifact types: {', '.join(artifact_types)}"
    )


def _page_range(pages: list[int]) -> str:
    if not pages:
        return "unknown"
    if len(pages) == 1:
        return str(pages[0])
    return f"{min(pages)}-{max(pages)}"


def _unique_pages(artifacts: list[Artifact]) -> list[int]:
    return sorted({item.page for item in artifacts})


def _artifact_types(artifacts: list[Artifact]) -> list[str]:
    by_type: defaultdict[str, int] = defaultdict(int)
    for artifact in artifacts:
        by_type[artifact.type.value] += 1
    return sorted(by_type)


def _word_count(text: str) -> int:
    return len(text.split())


def _chunk_id(doc_id: str, artifact_ids: list[str], level: str) -> str:
    payload = "|".join([doc_id, level, CHUNKER_VERSION, *artifact_ids])
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return f"{doc_id}:{level}:{digest}"
