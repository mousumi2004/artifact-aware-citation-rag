from pathlib import Path

import fitz
from PIL import Image

from artifact_rag.models import ArtifactType
from artifact_rag.pdf_parse import extract_artifacts


def create_text_pdf(path: Path) -> Path:
    document = fitz.open()
    page = document.new_page(width=300, height=300)
    page.insert_text(
        (40, 60),
        "Artifact-aware RAG preserves citations.\nVisit https://example.com/form\nDOI 10.1234/ABC.DEF",
        fontsize=12,
    )
    link_rect = fitz.Rect(40, 70, 200, 90)
    page.insert_link({"kind": fitz.LINK_URI, "from": link_rect, "uri": "https://example.com/form"})
    document.save(path)
    document.close()
    return path


def test_extract_artifacts_reads_text_and_visible_links(tmp_path: Path) -> None:
    pdf = create_text_pdf(tmp_path / "links.pdf")

    artifacts = extract_artifacts(pdf)

    text_artifacts = [item for item in artifacts if item.type == ArtifactType.TEXT]
    link_artifacts = [item for item in artifacts if item.type == ArtifactType.LINK]

    assert text_artifacts
    assert "Artifact-aware RAG preserves citations." in text_artifacts[0].clean_content
    assert all(item.bbox is not None for item in text_artifacts)
    assert any(item.clean_content == "https://example.com/form" for item in link_artifacts)
    assert any(item.metadata["target_type"] == "doi" for item in link_artifacts)
    assert any(item.metadata["source"] == "pdf_annotation" for item in link_artifacts)


def test_extract_artifacts_reads_images(tmp_path: Path, monkeypatch) -> None:
    image_dir = tmp_path / "silver" / "images"
    thumb_dir = tmp_path / "silver" / "thumbs"
    table_dir = tmp_path / "silver" / "tables"
    monkeypatch.setattr("artifact_rag.pdf_parse.SILVER_IMAGES_DIR", image_dir)
    monkeypatch.setattr("artifact_rag.pdf_parse.SILVER_THUMBNAILS_DIR", thumb_dir)
    monkeypatch.setattr("artifact_rag.pdf_parse.SILVER_TABLES_DIR", table_dir)

    image_path = tmp_path / "tiny.png"
    Image.new("RGB", (20, 20), color="red").save(image_path)

    pdf_path = tmp_path / "image.pdf"
    document = fitz.open()
    page = document.new_page(width=200, height=200)
    page.insert_image(fitz.Rect(40, 40, 100, 100), filename=image_path)
    document.save(pdf_path)
    document.close()

    artifacts = extract_artifacts(pdf_path)
    image_artifacts = [item for item in artifacts if item.type == ArtifactType.IMAGE]

    assert image_artifacts
    assert image_artifacts[0].metadata["asset_path"]
    assert Path(image_artifacts[0].metadata["asset_path"]).exists()
