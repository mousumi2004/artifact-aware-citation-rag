"""Shared data models for documents, artifacts, chunks, and evidence."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class ArtifactType(str, Enum):
    TEXT = "text"
    TABLE = "table"
    IMAGE = "image"
    LINK = "link"


class BoundingBox(BaseModel):
    """Normalized top-left bounding box coordinates."""

    x1: float = Field(ge=0.0, le=1.0)
    y1: float = Field(ge=0.0, le=1.0)
    x2: float = Field(ge=0.0, le=1.0)
    y2: float = Field(ge=0.0, le=1.0)


class DocumentRecord(BaseModel):
    doc_id: str
    sha256: str
    filename: str
    source_path: Path
    bronze_path: Path | None = None
    page_count: int | None = None
    encrypted: bool = False
    status: str = "pending"
    parser_version: str = "intake-v1"


class Artifact(BaseModel):
    artifact_id: str
    doc_id: str
    type: ArtifactType
    page: int
    order: int
    bbox: BoundingBox | None = None
    section_path: list[str] = Field(default_factory=list)
    raw_content: str = ""
    clean_content: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    parent_id: str | None = None
    artifact_ids: list[str]
    pages: list[int]
    section_path: list[str] = Field(default_factory=list)
    display_text: str
    search_text: str
    embedding_text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class Evidence(BaseModel):
    evidence_id: str
    chunk_id: str
    doc_id: str
    page: int | None = None
    section_path: list[str] = Field(default_factory=list)
    text: str


class SearchResult(BaseModel):
    chunk: Chunk
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None
    rrf_rank: int | None = None
