"""End-to-end processing pipeline helpers."""

from __future__ import annotations

from pathlib import Path

from artifact_rag.chunking import build_chunks, child_chunks
from artifact_rag.embeddings import build_embedding_index
from artifact_rag.ingest import DuplicateDocumentError, ingest_pdf
from artifact_rag.models import DocumentRecord
from artifact_rag.ollama_client import is_ollama_available
from artifact_rag.paths import BRONZE_DIR, ensure_data_dirs
from artifact_rag.pdf_parse import extract_artifacts
from artifact_rag.retrieve import rebuild_fts_index
from artifact_rag.storage import DEFAULT_DB_PATH, save_canonical_json, store_chunks, store_document


def process_pdf(path: Path, allow_existing: bool = True, db_path: Path = DEFAULT_DB_PATH) -> dict:
    """Process one PDF through ingestion, extraction, chunking, and indexing."""

    ensure_data_dirs()
    try:
        record = ingest_pdf(path, reject_duplicates=not allow_existing)
    except DuplicateDocumentError:
        record = ingest_pdf(path, reject_duplicates=False)

    pdf_path = record.bronze_path or record.source_path
    artifacts = extract_artifacts(pdf_path)
    chunks = build_chunks(artifacts)
    save_canonical_json(record, artifacts)
    store_document(record, artifacts, db_path=db_path)
    store_chunks(record.doc_id, chunks, db_path=db_path)
    rebuild_fts_index(db_path=db_path)

    embedding_status = "fallback"
    if is_ollama_available() and build_embedding_index(child_chunks(chunks)):
        embedding_status = "qwen_ollama"

    return {
        "doc_id": record.doc_id,
        "filename": record.filename,
        "artifacts": len(artifacts),
        "chunks": len(chunks),
        "child_chunks": len(child_chunks(chunks)),
        "embedding_status": embedding_status,
    }


def process_bronze_directory(directory: Path = BRONZE_DIR, db_path: Path = DEFAULT_DB_PATH) -> list[dict]:
    """Reprocess every PDF in Bronze storage."""

    ensure_data_dirs()
    results: list[dict] = []
    for path in sorted(directory.glob("*.pdf")):
        results.append(process_pdf(path, allow_existing=True, db_path=db_path))
    return results


def process_uploaded_file(path: Path, db_path: Path = DEFAULT_DB_PATH) -> dict:
    """Process a newly uploaded PDF path."""

    return process_pdf(path, allow_existing=False, db_path=db_path)
