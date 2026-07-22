"""Structure-aware hierarchical chunking."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from itertools import groupby

from artifact_rag.models import Artifact, Chunk


CHUNKER_VERSION = "structure-semantic-hierarchical-v2"
DEFAULT_CHILD_TARGET_WORDS = 90
DEFAULT_CHILD_MAX_WORDS = 130
DEFAULT_CHILD_OVERLAP_SENTENCES = 1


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

        for segment_index, child_unit in enumerate(
            _group_child_units(
            section_artifacts,
            target_words=child_target_words,
            max_words=child_max_words,
            overlap_sentences=DEFAULT_CHILD_OVERLAP_SENTENCES,
            ),
            start=1,
        ):
            child_artifacts = child_unit["artifacts"]
            child_pages = _unique_pages(child_artifacts)
            child_types = _artifact_types(child_artifacts)
            child_text = child_unit["text"]
            child_breadcrumb = _breadcrumb(doc_id, section_path, child_pages, child_types)
            chunks.append(
                Chunk(
                    chunk_id=_chunk_id(
                        doc_id,
                        [item.artifact_id for item in child_artifacts],
                        "child",
                        segment_index,
                    ),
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


def _group_child_units(
    artifacts: list[Artifact],
    target_words: int,
    max_words: int,
    overlap_sentences: int,
) -> list[dict]:
    groups: list[dict] = []
    current_artifacts: list[Artifact] = []
    current_sentences: list[tuple[Artifact, str]] = []
    current_words = 0

    for artifact in artifacts:
        for sentence in _sentences(artifact.clean_content):
            sentence_words = _word_count(sentence)
            if current_sentences and (
                current_words >= target_words or current_words + sentence_words > max_words
            ):
                groups.append(_child_unit(current_sentences))
                overlap = current_sentences[-overlap_sentences:] if overlap_sentences else []
                current_sentences = list(overlap)
                current_artifacts = [item[0] for item in current_sentences]
                current_words = sum(_word_count(item[1]) for item in current_sentences)

            current_sentences.append((artifact, sentence))
            current_artifacts.append(artifact)
            current_words += sentence_words

    if current_sentences:
        groups.append(_child_unit(current_sentences))
    return groups


def _child_unit(sentences: list[tuple[Artifact, str]]) -> dict:
    artifacts: list[Artifact] = []
    seen: set[str] = set()
    for artifact, _ in sentences:
        if artifact.artifact_id not in seen:
            artifacts.append(artifact)
            seen.add(artifact.artifact_id)
    return {
        "artifacts": artifacts,
        "text": " ".join(sentence for _, sentence in sentences).strip(),
    }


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


def _sentences(text: str) -> list[str]:
    normalized = " ".join(text.split())
    if not normalized:
        return []
    sentences: list[str] = []
    start = 0
    for index, character in enumerate(normalized):
        if character in ".!?":
            sentence = normalized[start : index + 1].strip()
            if sentence:
                sentences.append(sentence)
            start = index + 1
    tail = normalized[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def _chunk_id(
    doc_id: str,
    artifact_ids: list[str],
    level: str,
    segment_index: int | None = None,
) -> str:
    segment = "" if segment_index is None else str(segment_index)
    payload = "|".join([doc_id, level, CHUNKER_VERSION, segment, *artifact_ids])
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return f"{doc_id}:{level}:{digest}"
