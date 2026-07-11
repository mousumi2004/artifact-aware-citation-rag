"""PDF parsing and low-level PDF sidecar extraction."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from artifact_rag.ingest import fingerprint_pdf
from artifact_rag.models import Artifact, ArtifactType, BoundingBox
from artifact_rag.normalize import clean_text
from artifact_rag.ocr import ocr_image
from artifact_rag.paths import SILVER_IMAGES_DIR, SILVER_TABLES_DIR, SILVER_THUMBNAILS_DIR, ensure_data_dirs


VISIBLE_LINK_PATTERN = re.compile(
    r"(?P<url>https?://[^\s<>)\]]+|www\.[^\s<>)\]]+)"
    r"|(?P<doi>\b10\.\d{4,9}/[-._;()/:A-Z0-9]+\b)"
    r"|(?P<email>\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b)",
    re.IGNORECASE,
)


def extract_artifacts(path: Path, render_assets: bool = True) -> list[Artifact]:
    """Extract ordered text, table, image, and link artifacts from a PDF.

    Docling can be added as a richer primary parser later; this PyMuPDF sidecar
    already preserves low-level PDF objects, coordinates, links, and images.
    """

    try:
        import fitz
    except ModuleNotFoundError as error:
        raise RuntimeError("PyMuPDF is required for Step 4 PDF extraction.") from error

    record = fingerprint_pdf(path)
    ensure_data_dirs()
    document = fitz.open(path)
    artifacts: list[Artifact] = []
    order = 0

    try:
        for page_index, page in enumerate(document):
            page_number = page_index + 1
            page_width = float(page.rect.width) or 1.0
            page_height = float(page.rect.height) or 1.0
            if render_assets:
                _save_page_thumbnail(page, record.doc_id, page_number)

            blocks = page.get_text("blocks", sort=True)
            for block in blocks:
                x1, y1, x2, y2, text, *_ = block
                if not str(text).strip():
                    continue

                order += 1
                bbox = _normalize_bbox(x1, y1, x2, y2, page_width, page_height)
                artifact_id = f"{record.doc_id}:p{page_number}:a{order}"
                cleaned = clean_text(str(text))

                artifacts.append(
                    Artifact(
                        artifact_id=artifact_id,
                        doc_id=record.doc_id,
                        type=ArtifactType.TEXT,
                        page=page_number,
                        order=order,
                        bbox=bbox,
                        raw_content=str(text).strip(),
                        clean_content=cleaned,
                    )
                )

                artifacts.extend(
                    _visible_link_artifacts(
                        doc_id=record.doc_id,
                        page=page_number,
                        order_start=order,
                        parent_artifact_id=artifact_id,
                        text=cleaned,
                        bbox=bbox,
                    )
                )
                order = max(order, artifacts[-1].order)

            table_artifacts, order = _extract_table_artifacts(
                page=page,
                doc_id=record.doc_id,
                page_number=page_number,
                order=order,
                page_width=page_width,
                page_height=page_height,
            )
            artifacts.extend(table_artifacts)

            image_artifacts, order = _extract_image_artifacts(
                document=document,
                page=page,
                doc_id=record.doc_id,
                page_number=page_number,
                order=order,
                page_width=page_width,
                page_height=page_height,
                render_assets=render_assets,
            )
            artifacts.extend(image_artifacts)

            for link in page.get_links():
                target = link.get("uri") or link.get("page") or link.get("to")
                if target is None:
                    continue
                order += 1
                rect = link.get("from")
                bbox = None
                if rect is not None:
                    bbox = _normalize_bbox(
                        rect.x0,
                        rect.y0,
                        rect.x1,
                        rect.y1,
                        page_width,
                        page_height,
                    )
                artifacts.append(
                    Artifact(
                        artifact_id=f"{record.doc_id}:p{page_number}:a{order}",
                        doc_id=record.doc_id,
                        type=ArtifactType.LINK,
                        page=page_number,
                        order=order,
                        bbox=bbox,
                        raw_content=str(target),
                        clean_content=str(target),
                        metadata={
                            "source": "pdf_annotation",
                            "target_type": _classify_link_target(str(target)),
                            "raw_link": _json_safe_link(link),
                        },
                    )
                )
    finally:
        document.close()

    return artifacts


def _extract_table_artifacts(
    page: Any,
    doc_id: str,
    page_number: int,
    order: int,
    page_width: float,
    page_height: float,
) -> tuple[list[Artifact], int]:
    artifacts: list[Artifact] = []
    finder = getattr(page, "find_tables", None)
    if finder is None:
        return artifacts, order

    try:
        tables = finder()
    except Exception:
        return artifacts, order

    for table_index, table in enumerate(getattr(tables, "tables", []), start=1):
        rows = table.extract()
        if not rows:
            continue
        markdown = _table_to_markdown(rows)
        if not markdown:
            continue

        order += 1
        bbox = None
        if getattr(table, "bbox", None):
            x1, y1, x2, y2 = table.bbox
            bbox = _normalize_bbox(x1, y1, x2, y2, page_width, page_height)

        table_dir = SILVER_TABLES_DIR / doc_id
        table_dir.mkdir(parents=True, exist_ok=True)
        table_path = table_dir / f"page_{page_number:04d}_table_{table_index:02d}.md"
        table_path.write_text(markdown, encoding="utf-8")

        artifacts.append(
            Artifact(
                artifact_id=f"{doc_id}:p{page_number}:a{order}:table_{table_index}",
                doc_id=doc_id,
                type=ArtifactType.TABLE,
                page=page_number,
                order=order,
                bbox=bbox,
                raw_content=markdown,
                clean_content=clean_text(markdown),
                metadata={
                    "source": "pymupdf_table_detection",
                    "table_index": table_index,
                    "row_count": len(rows),
                    "column_count": max((len(row) for row in rows), default=0),
                    "asset_path": str(table_path),
                },
            )
        )
    return artifacts, order


def _extract_image_artifacts(
    document: Any,
    page: Any,
    doc_id: str,
    page_number: int,
    order: int,
    page_width: float,
    page_height: float,
    render_assets: bool,
) -> tuple[list[Artifact], int]:
    artifacts: list[Artifact] = []
    seen_rects: set[str] = set()
    image_dir = SILVER_IMAGES_DIR / doc_id
    if render_assets:
        image_dir.mkdir(parents=True, exist_ok=True)

    for image_index, image_info in enumerate(page.get_images(full=True), start=1):
        xref = image_info[0]
        rects = page.get_image_rects(xref)
        if not rects:
            rects = [None]
        for placement_index, rect in enumerate(rects, start=1):
            rect_key = f"{xref}:{placement_index}:{rect}"
            if rect_key in seen_rects:
                continue
            seen_rects.add(rect_key)
            order += 1

            asset_path = None
            image_sha = None
            extension = "png"
            if render_assets:
                try:
                    extracted = document.extract_image(xref)
                    image_bytes = extracted.get("image", b"")
                    extension = extracted.get("ext", "png")
                    image_sha = hashlib.sha256(image_bytes).hexdigest()
                    asset_path = image_dir / f"page_{page_number:04d}_image_{image_index:02d}_{placement_index:02d}.{extension}"
                    asset_path.write_bytes(image_bytes)
                except Exception:
                    asset_path = _save_page_crop(page, doc_id, page_number, image_index, placement_index, rect)

            bbox = None
            if rect is not None:
                bbox = _normalize_bbox(rect.x0, rect.y0, rect.x1, rect.y1, page_width, page_height)

            ocr_text = ocr_image(asset_path) if asset_path else ""
            proxy_text = _image_proxy_text(doc_id, page_number, image_index, ocr_text)
            artifacts.append(
                Artifact(
                    artifact_id=f"{doc_id}:p{page_number}:a{order}:image_{image_index}_{placement_index}",
                    doc_id=doc_id,
                    type=ArtifactType.IMAGE,
                    page=page_number,
                    order=order,
                    bbox=bbox,
                    raw_content=proxy_text,
                    clean_content=proxy_text,
                    metadata={
                        "source": "pymupdf_image",
                        "xref": xref,
                        "image_index": image_index,
                        "placement_index": placement_index,
                        "asset_path": str(asset_path) if asset_path else None,
                        "format": extension,
                        "sha256": image_sha,
                        "ocr_text": ocr_text,
                    },
                )
            )
    return artifacts, order


def _save_page_thumbnail(page: Any, doc_id: str, page_number: int) -> Path | None:
    try:
        thumb_dir = SILVER_THUMBNAILS_DIR / doc_id
        thumb_dir.mkdir(parents=True, exist_ok=True)
        path = thumb_dir / f"page_{page_number:04d}.png"
        pixmap = page.get_pixmap(matrix=page.parent.Matrix(0.25, 0.25) if False else None)
        pixmap.save(path)
        return path
    except Exception:
        return None


def _save_page_crop(
    page: Any,
    doc_id: str,
    page_number: int,
    image_index: int,
    placement_index: int,
    rect: Any,
) -> Path | None:
    if rect is None:
        return None
    try:
        image_dir = SILVER_IMAGES_DIR / doc_id
        image_dir.mkdir(parents=True, exist_ok=True)
        path = image_dir / f"page_{page_number:04d}_crop_{image_index:02d}_{placement_index:02d}.png"
        pixmap = page.get_pixmap(clip=rect)
        pixmap.save(path)
        return path
    except Exception:
        return None


def _table_to_markdown(rows: list[list[Any]]) -> str:
    cleaned_rows = [["" if cell is None else clean_text(str(cell)) for cell in row] for row in rows]
    if not cleaned_rows:
        return ""
    width = max(len(row) for row in cleaned_rows)
    normalized = [row + [""] * (width - len(row)) for row in cleaned_rows]
    header = normalized[0]
    separator = ["---"] * width
    body = normalized[1:]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in body)
    return "\n".join(lines)


def _image_proxy_text(doc_id: str, page_number: int, image_index: int, ocr_text: str = "") -> str:
    return (
        f"Document: {doc_id}\n"
        f"Page: {page_number}\n"
        f"Artifact: Image {image_index}\n"
        "Caption: Not detected yet.\n"
        f"OCR: {ocr_text or 'No OCR text detected or OCR backend unavailable.'}"
    )


def _visible_link_artifacts(
    doc_id: str,
    page: int,
    order_start: int,
    parent_artifact_id: str,
    text: str,
    bbox: BoundingBox | None,
) -> list[Artifact]:
    artifacts: list[Artifact] = []
    order = order_start
    for match in VISIBLE_LINK_PATTERN.finditer(text):
        target = match.group(0).rstrip(".,;:")
        order += 1
        artifacts.append(
            Artifact(
                artifact_id=f"{doc_id}:p{page}:a{order}:link_{_short_hash(target)}",
                doc_id=doc_id,
                type=ArtifactType.LINK,
                page=page,
                order=order,
                bbox=bbox,
                raw_content=target,
                clean_content=target,
                metadata={
                    "source": "visible_text",
                    "parent_artifact_id": parent_artifact_id,
                    "target_type": _classify_link_target(target),
                },
            )
        )
    return artifacts


def _normalize_bbox(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    page_width: float,
    page_height: float,
) -> BoundingBox:
    return BoundingBox(
        x1=max(0.0, min(1.0, x1 / page_width)),
        y1=max(0.0, min(1.0, y1 / page_height)),
        x2=max(0.0, min(1.0, x2 / page_width)),
        y2=max(0.0, min(1.0, y2 / page_height)),
    )


def _classify_link_target(target: str) -> str:
    lowered = target.lower()
    if lowered.startswith(("http://", "https://", "www.")):
        return "external_url"
    if lowered.startswith("mailto:") or "@" in lowered:
        return "email"
    if lowered.startswith("10."):
        return "doi"
    if lowered.isdigit():
        return "internal_page"
    return "unknown"


def _short_hash(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:8]


def _json_safe_link(link: dict) -> dict[str, str | int | float | bool | None]:
    safe: dict[str, str | int | float | bool | None] = {}
    for key, value in link.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            safe[key] = value
        else:
            safe[key] = str(value)
    return safe
