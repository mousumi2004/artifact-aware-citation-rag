"""SQLite and JSON storage helpers."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Iterable

from artifact_rag.models import Artifact, ArtifactType, Chunk, DocumentRecord
from artifact_rag.paths import GOLD_DIR, SILVER_DIR


DEFAULT_DB_PATH = GOLD_DIR / "metadata.sqlite"


SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    sha256 TEXT NOT NULL UNIQUE,
    filename TEXT NOT NULL,
    source_path TEXT NOT NULL,
    bronze_path TEXT,
    page_count INTEGER,
    encrypted INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    parser_version TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    type TEXT NOT NULL,
    page INTEGER NOT NULL,
    reading_order INTEGER NOT NULL,
    bbox_json TEXT,
    section_path_json TEXT NOT NULL,
    raw_content TEXT NOT NULL,
    clean_content TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_artifacts_doc_order
ON artifacts (doc_id, page, reading_order);

CREATE TABLE IF NOT EXISTS links (
    artifact_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    page INTEGER NOT NULL,
    target TEXT NOT NULL,
    target_type TEXT NOT NULL,
    source TEXT NOT NULL,
    parent_artifact_id TEXT,
    FOREIGN KEY (artifact_id) REFERENCES artifacts(artifact_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS edges (
    from_id TEXT NOT NULL,
    relation TEXT NOT NULL,
    to_id TEXT NOT NULL,
    source TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 1.0,
    PRIMARY KEY (from_id, relation, to_id, source)
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    parent_id TEXT,
    artifact_ids_json TEXT NOT NULL,
    pages_json TEXT NOT NULL,
    section_path_json TEXT NOT NULL,
    display_text TEXT NOT NULL,
    search_text TEXT NOT NULL,
    embedding_text TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
);
"""


def initialize_database(path: Path = DEFAULT_DB_PATH) -> None:
    """Initialize metadata tables."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as connection:
        connection.executescript(SCHEMA)


def save_canonical_json(
    record: DocumentRecord,
    artifacts: list[Artifact],
    directory: Path = SILVER_DIR,
) -> Path:
    """Save one document's canonical artifact representation as JSON."""

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{record.doc_id}.canonical.json"
    payload = {
        "document": record.model_dump(mode="json"),
        "artifacts": [artifact.model_dump(mode="json") for artifact in artifacts],
    }
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, sort_keys=True)
    return path


def load_canonical_json(path: Path) -> tuple[DocumentRecord, list[Artifact]]:
    """Load canonical document JSON."""

    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    record = DocumentRecord.model_validate(payload["document"])
    artifacts = [Artifact.model_validate(item) for item in payload["artifacts"]]
    return record, artifacts


def store_document(
    record: DocumentRecord,
    artifacts: Iterable[Artifact],
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    """Upsert a document and its artifacts into SQLite."""

    initialize_database(db_path)
    artifact_list = list(artifacts)
    with sqlite3.connect(db_path) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(
            """
            INSERT INTO documents (
                doc_id, sha256, filename, source_path, bronze_path, page_count,
                encrypted, status, parser_version
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(doc_id) DO UPDATE SET
                sha256=excluded.sha256,
                filename=excluded.filename,
                source_path=excluded.source_path,
                bronze_path=excluded.bronze_path,
                page_count=excluded.page_count,
                encrypted=excluded.encrypted,
                status=excluded.status,
                parser_version=excluded.parser_version
            """,
            (
                record.doc_id,
                record.sha256,
                record.filename,
                str(record.source_path),
                str(record.bronze_path) if record.bronze_path else None,
                record.page_count,
                int(record.encrypted),
                record.status,
                record.parser_version,
            ),
        )
        connection.execute("DELETE FROM artifacts WHERE doc_id = ?", (record.doc_id,))
        connection.executemany(
            """
            INSERT INTO artifacts (
                artifact_id, doc_id, type, page, reading_order, bbox_json,
                section_path_json, raw_content, clean_content, metadata_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [_artifact_row(artifact) for artifact in artifact_list],
        )
        link_rows = [_link_row(artifact) for artifact in artifact_list if artifact.type == ArtifactType.LINK]
        connection.executemany(
            """
            INSERT OR REPLACE INTO links (
                artifact_id, doc_id, page, target, target_type, source, parent_artifact_id
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            link_rows,
        )


def load_artifacts(doc_id: str, db_path: Path = DEFAULT_DB_PATH) -> list[Artifact]:
    """Load a document's artifacts from SQLite in reading order."""

    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT * FROM artifacts
            WHERE doc_id = ?
            ORDER BY page, reading_order
            """,
            (doc_id,),
        ).fetchall()
    return [_artifact_from_row(row) for row in rows]


def store_chunks(
    doc_id: str,
    chunks: Iterable[Chunk],
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    """Replace a document's chunks in SQLite."""

    initialize_database(db_path)
    chunk_list = list(chunks)
    with sqlite3.connect(db_path) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
        connection.executemany(
            """
            INSERT INTO chunks (
                chunk_id, doc_id, parent_id, artifact_ids_json, pages_json,
                section_path_json, display_text, search_text, embedding_text, metadata_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [_chunk_row(chunk) for chunk in chunk_list],
        )


def load_chunks(
    doc_id: str | None = None,
    db_path: Path = DEFAULT_DB_PATH,
    level: str | None = None,
) -> list[Chunk]:
    """Load chunks from SQLite."""

    query = "SELECT * FROM chunks"
    params: list[str] = []
    clauses: list[str] = []
    if doc_id is not None:
        clauses.append("doc_id = ?")
        params.append(doc_id)
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += """
    ORDER BY
        doc_id,
        CASE json_extract(metadata_json, '$.level')
            WHEN 'parent' THEN 0
            WHEN 'child' THEN 1
            ELSE 2
        END,
        chunk_id
    """

    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(query, params).fetchall()

    chunks = [_chunk_from_row(row) for row in rows]
    if level is not None:
        chunks = [chunk for chunk in chunks if chunk.metadata.get("level") == level]
    return chunks


def _artifact_row(artifact: Artifact) -> tuple:
    bbox = artifact.bbox.model_dump(mode="json") if artifact.bbox else None
    return (
        artifact.artifact_id,
        artifact.doc_id,
        artifact.type.value,
        artifact.page,
        artifact.order,
        json.dumps(bbox, sort_keys=True) if bbox else None,
        json.dumps(artifact.section_path, sort_keys=True),
        artifact.raw_content,
        artifact.clean_content,
        json.dumps(artifact.metadata, sort_keys=True),
    )


def _link_row(artifact: Artifact) -> tuple:
    return (
        artifact.artifact_id,
        artifact.doc_id,
        artifact.page,
        artifact.clean_content,
        artifact.metadata.get("target_type", "unknown"),
        artifact.metadata.get("source", "unknown"),
        artifact.metadata.get("parent_artifact_id"),
    )


def _artifact_from_row(row: sqlite3.Row) -> Artifact:
    bbox = json.loads(row["bbox_json"]) if row["bbox_json"] else None
    return Artifact(
        artifact_id=row["artifact_id"],
        doc_id=row["doc_id"],
        type=ArtifactType(row["type"]),
        page=row["page"],
        order=row["reading_order"],
        bbox=bbox,
        section_path=json.loads(row["section_path_json"]),
        raw_content=row["raw_content"],
        clean_content=row["clean_content"],
        metadata=json.loads(row["metadata_json"]),
    )


def _chunk_row(chunk: Chunk) -> tuple:
    return (
        chunk.chunk_id,
        chunk.doc_id,
        chunk.parent_id,
        json.dumps(chunk.artifact_ids, sort_keys=True),
        json.dumps(chunk.pages, sort_keys=True),
        json.dumps(chunk.section_path, sort_keys=True),
        chunk.display_text,
        chunk.search_text,
        chunk.embedding_text,
        json.dumps(chunk.metadata, sort_keys=True),
    )


def _chunk_from_row(row: sqlite3.Row) -> Chunk:
    return Chunk(
        chunk_id=row["chunk_id"],
        doc_id=row["doc_id"],
        parent_id=row["parent_id"],
        artifact_ids=json.loads(row["artifact_ids_json"]),
        pages=json.loads(row["pages_json"]),
        section_path=json.loads(row["section_path_json"]),
        display_text=row["display_text"],
        search_text=row["search_text"],
        embedding_text=row["embedding_text"],
        metadata=json.loads(row["metadata_json"]),
    )
