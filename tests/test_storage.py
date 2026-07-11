from pathlib import Path

from artifact_rag.models import Artifact, ArtifactType, BoundingBox, DocumentRecord
from artifact_rag.storage import (
    initialize_database,
    load_artifacts,
    load_chunks,
    load_canonical_json,
    save_canonical_json,
    store_chunks,
    store_document,
)


def sample_record(tmp_path: Path) -> DocumentRecord:
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
    return DocumentRecord(
        doc_id="doc_abc123",
        sha256="abc123",
        filename="sample.pdf",
        source_path=pdf,
        bronze_path=tmp_path / "bronze" / "doc_abc123_sample.pdf",
        page_count=1,
        encrypted=False,
        status="ingested",
    )


def sample_artifacts() -> list[Artifact]:
    return [
        Artifact(
            artifact_id="doc_abc123:p1:a1",
            doc_id="doc_abc123",
            type=ArtifactType.TEXT,
            page=1,
            order=1,
            bbox=BoundingBox(x1=0.1, y1=0.1, x2=0.8, y2=0.2),
            raw_content="Visit https://example.com",
            clean_content="Visit https://example.com",
        ),
        Artifact(
            artifact_id="doc_abc123:p1:a2:link_123",
            doc_id="doc_abc123",
            type=ArtifactType.LINK,
            page=1,
            order=2,
            bbox=BoundingBox(x1=0.1, y1=0.1, x2=0.8, y2=0.2),
            raw_content="https://example.com",
            clean_content="https://example.com",
            metadata={
                "source": "visible_text",
                "target_type": "external_url",
                "parent_artifact_id": "doc_abc123:p1:a1",
            },
        ),
    ]


def test_initialize_database_creates_tables(tmp_path: Path) -> None:
    db_path = tmp_path / "metadata.sqlite"

    initialize_database(db_path)

    assert db_path.exists()


def test_canonical_json_round_trip(tmp_path: Path) -> None:
    record = sample_record(tmp_path)
    artifacts = sample_artifacts()

    json_path = save_canonical_json(record, artifacts, tmp_path)
    loaded_record, loaded_artifacts = load_canonical_json(json_path)

    assert loaded_record.doc_id == record.doc_id
    assert [item.artifact_id for item in loaded_artifacts] == [
        "doc_abc123:p1:a1",
        "doc_abc123:p1:a2:link_123",
    ]


def test_store_document_round_trips_artifacts(tmp_path: Path) -> None:
    record = sample_record(tmp_path)
    artifacts = sample_artifacts()
    db_path = tmp_path / "metadata.sqlite"

    store_document(record, artifacts, db_path)
    loaded = load_artifacts(record.doc_id, db_path)

    assert [item.artifact_id for item in loaded] == [
        "doc_abc123:p1:a1",
        "doc_abc123:p1:a2:link_123",
    ]
    assert loaded[1].metadata["target_type"] == "external_url"


def test_store_chunks_round_trips_chunks(tmp_path: Path) -> None:
    from artifact_rag.chunking import build_chunks

    record = sample_record(tmp_path)
    artifacts = sample_artifacts()
    db_path = tmp_path / "metadata.sqlite"

    store_document(record, artifacts, db_path)
    chunks = build_chunks(artifacts, child_target_words=5, child_max_words=20)
    store_chunks(record.doc_id, chunks, db_path)
    loaded = load_chunks(record.doc_id, db_path)

    assert [chunk.chunk_id for chunk in loaded] == [chunk.chunk_id for chunk in chunks]
    assert any(chunk.metadata["level"] == "parent" for chunk in loaded)
    assert any(chunk.metadata["level"] == "child" for chunk in loaded)
