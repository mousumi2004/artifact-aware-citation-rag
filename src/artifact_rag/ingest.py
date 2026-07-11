"""PDF intake, fingerprinting, and Bronze storage."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any

from artifact_rag.models import DocumentRecord
from artifact_rag.paths import BRONZE_DIR, GOLD_DIR, ensure_data_dirs


REGISTRY_PATH = GOLD_DIR / "documents.json"


class DuplicateDocumentError(ValueError):
    """Raised when a PDF with the same SHA-256 is already registered."""


class InvalidPdfError(ValueError):
    """Raised when the input file is not a readable PDF candidate."""


def sha256_file(path: Path) -> str:
    """Compute SHA-256 without loading the whole file into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint_pdf(path: Path) -> DocumentRecord:
    """Return stable identity and basic PDF metadata for a PDF."""

    pdf_path = path.resolve()
    _validate_pdf_candidate(pdf_path)

    sha256 = sha256_file(pdf_path)
    page_count, encrypted = _read_pdf_metadata(pdf_path)

    return DocumentRecord(
        doc_id=f"doc_{sha256[:12]}",
        sha256=sha256,
        filename=pdf_path.name,
        source_path=pdf_path,
        page_count=page_count,
        encrypted=encrypted,
        status="fingerprinted",
    )


def ingest_pdf(path: Path, reject_duplicates: bool = True) -> DocumentRecord:
    """Fingerprint a PDF, copy it to Bronze storage, and update the registry."""

    ensure_data_dirs()
    record = fingerprint_pdf(path)
    registry = load_document_registry()

    existing = registry.get(record.sha256)
    if existing and reject_duplicates:
        raise DuplicateDocumentError(
            f"{record.filename} duplicates existing document {existing['doc_id']}."
        )
    if existing and not reject_duplicates:
        return DocumentRecord.model_validate(existing)

    bronze_path = _bronze_pdf_path(record)
    shutil.copy2(record.source_path, bronze_path)
    record.bronze_path = bronze_path
    record.status = "ingested"

    registry[record.sha256] = record.model_dump(mode="json")
    save_document_registry(registry)
    return record


def load_document_registry() -> dict[str, dict[str, Any]]:
    """Load the JSON document registry keyed by SHA-256."""

    if not REGISTRY_PATH.exists():
        return {}
    with REGISTRY_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_document_registry(registry: dict[str, dict[str, Any]]) -> None:
    """Persist the JSON document registry."""

    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    with REGISTRY_PATH.open("w", encoding="utf-8") as file:
        json.dump(registry, file, indent=2, sort_keys=True)


def _validate_pdf_candidate(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)
    if not path.is_file():
        raise InvalidPdfError(f"{path} is not a file.")
    if path.suffix.lower() != ".pdf":
        raise InvalidPdfError(f"{path.name} is not a PDF file.")

    with path.open("rb") as file:
        header = file.read(5)
    if header != b"%PDF-":
        raise InvalidPdfError(f"{path.name} does not start with a PDF header.")


def _read_pdf_metadata(path: Path) -> tuple[int | None, bool]:
    try:
        return _read_pdf_metadata_with_pymupdf(path)
    except ModuleNotFoundError:
        return _read_pdf_metadata_from_bytes(path)


def _read_pdf_metadata_with_pymupdf(path: Path) -> tuple[int | None, bool]:
    import fitz

    document = fitz.open(path)
    try:
        return document.page_count, document.is_encrypted
    finally:
        document.close()


def _read_pdf_metadata_from_bytes(path: Path) -> tuple[int | None, bool]:
    data = path.read_bytes()
    encrypted = b"/Encrypt" in data

    # Fallback only: enough for intake tests and simple born-digital PDFs.
    page_matches = re.findall(rb"/Type\s*/Page\b", data)
    pages_count_matches = re.findall(rb"/Count\s+(\d+)", data)
    if page_matches:
        return len(page_matches), encrypted
    if pages_count_matches:
        return max(int(value) for value in pages_count_matches), encrypted
    return None, encrypted


def _bronze_pdf_path(record: DocumentRecord) -> Path:
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", record.filename)
    return BRONZE_DIR / f"{record.doc_id}_{safe_name}"
