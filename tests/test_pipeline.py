from pathlib import Path

import fitz

from artifact_rag.pipeline import process_pdf


def create_pdf(path: Path) -> Path:
    document = fitz.open()
    page = document.new_page(width=300, height=300)
    page.insert_text((40, 60), "Employees request leave through the HR portal.", fontsize=12)
    document.save(path)
    document.close()
    return path


def test_process_pdf_builds_artifacts_and_chunks(tmp_path: Path, monkeypatch) -> None:
    data_dir = tmp_path / "data"
    bronze = data_dir / "bronze"
    silver = data_dir / "silver"
    gold = data_dir / "gold"

    monkeypatch.setattr("artifact_rag.paths.BRONZE_DIR", bronze)
    monkeypatch.setattr("artifact_rag.paths.SILVER_DIR", silver)
    monkeypatch.setattr("artifact_rag.paths.GOLD_DIR", gold)
    monkeypatch.setattr("artifact_rag.paths.SILVER_IMAGES_DIR", silver / "images")
    monkeypatch.setattr("artifact_rag.paths.SILVER_THUMBNAILS_DIR", silver / "page_thumbnails")
    monkeypatch.setattr("artifact_rag.paths.SILVER_TABLES_DIR", silver / "tables")

    monkeypatch.setattr("artifact_rag.ingest.BRONZE_DIR", bronze)
    monkeypatch.setattr("artifact_rag.ingest.GOLD_DIR", gold)
    monkeypatch.setattr("artifact_rag.ingest.REGISTRY_PATH", gold / "documents.json")
    monkeypatch.setattr("artifact_rag.storage.SILVER_DIR", silver)
    monkeypatch.setattr("artifact_rag.storage.GOLD_DIR", gold)
    monkeypatch.setattr("artifact_rag.storage.DEFAULT_DB_PATH", gold / "metadata.sqlite")
    monkeypatch.setattr("artifact_rag.retrieve.DEFAULT_DB_PATH", gold / "metadata.sqlite")
    monkeypatch.setattr("artifact_rag.pipeline.DEFAULT_DB_PATH", gold / "metadata.sqlite")
    monkeypatch.setattr("artifact_rag.pdf_parse.SILVER_IMAGES_DIR", silver / "images")
    monkeypatch.setattr("artifact_rag.pdf_parse.SILVER_THUMBNAILS_DIR", silver / "page_thumbnails")
    monkeypatch.setattr("artifact_rag.pdf_parse.SILVER_TABLES_DIR", silver / "tables")
    monkeypatch.setattr("artifact_rag.pipeline.BRONZE_DIR", bronze)
    called = {}

    def fake_build_embedding_index(chunks):
        called["chunk_count"] = len(chunks)
        return True

    monkeypatch.setattr("artifact_rag.pipeline.build_embedding_index", fake_build_embedding_index)

    pdf = create_pdf(tmp_path / "leave.pdf")

    result = process_pdf(pdf, db_path=gold / "metadata.sqlite")

    assert result["artifacts"] >= 1
    assert result["child_chunks"] >= 1
    assert result["embedding_status"] == "huggingface_qwen3"
    assert called["chunk_count"] == result["child_chunks"]
    assert (gold / "metadata.sqlite").exists()
