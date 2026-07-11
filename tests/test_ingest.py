from pathlib import Path

import pytest

from artifact_rag.ingest import DuplicateDocumentError, fingerprint_pdf, ingest_pdf


MINIMAL_PDF = b"""%PDF-1.4
1 0 obj
<< /Type /Catalog /Pages 2 0 R >>
endobj
2 0 obj
<< /Type /Pages /Kids [3 0 R] /Count 1 >>
endobj
3 0 obj
<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>
endobj
trailer
<< /Root 1 0 R >>
%%EOF
"""


def write_pdf(path: Path) -> Path:
    path.write_bytes(MINIMAL_PDF)
    return path


def test_fingerprint_pdf_is_stable(tmp_path: Path) -> None:
    pdf = write_pdf(tmp_path / "sample.pdf")

    first = fingerprint_pdf(pdf)
    second = fingerprint_pdf(pdf)

    assert first.doc_id == second.doc_id
    assert first.sha256 == second.sha256
    assert first.page_count == 1
    assert first.encrypted is False
    assert first.status == "fingerprinted"


def test_ingest_pdf_copies_to_bronze_and_rejects_duplicate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bronze = tmp_path / "data" / "bronze"
    gold = tmp_path / "data" / "gold"
    monkeypatch.setattr("artifact_rag.ingest.BRONZE_DIR", bronze)
    monkeypatch.setattr("artifact_rag.ingest.GOLD_DIR", gold)
    monkeypatch.setattr("artifact_rag.ingest.REGISTRY_PATH", gold / "documents.json")
    monkeypatch.setattr("artifact_rag.paths.BRONZE_DIR", bronze)
    monkeypatch.setattr("artifact_rag.paths.GOLD_DIR", gold)
    monkeypatch.setattr("artifact_rag.paths.SILVER_DIR", tmp_path / "data" / "silver")

    pdf = write_pdf(tmp_path / "sample.pdf")

    record = ingest_pdf(pdf)

    assert record.status == "ingested"
    assert record.bronze_path is not None
    assert record.bronze_path.exists()

    with pytest.raises(DuplicateDocumentError):
        ingest_pdf(pdf)
