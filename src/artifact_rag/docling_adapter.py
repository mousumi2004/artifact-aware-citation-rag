"""Optional Docling parser adapter.

The project keeps PyMuPDF as the reliable sidecar parser. When Docling is
installed, this adapter can be expanded to enrich artifacts with Docling's
section hierarchy, table structure, captions, and OCR output.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def parse_with_docling(path: Path) -> Any | None:
    """Return a Docling document when Docling is installed, else None."""

    try:
        from docling.document_converter import DocumentConverter
    except ModuleNotFoundError:
        return None

    try:
        converter = DocumentConverter()
        result = converter.convert(path)
    except Exception:
        return None
    return getattr(result, "document", None)
