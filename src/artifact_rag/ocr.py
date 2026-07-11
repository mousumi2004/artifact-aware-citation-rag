"""Optional OCR backends for scanned pages and image artifacts."""

from __future__ import annotations

from pathlib import Path


def ocr_image(path: Path) -> str:
    """OCR an image if a supported local OCR backend is installed."""

    text = _rapidocr_text(path)
    if text:
        return text
    text = _pytesseract_text(path)
    if text:
        return text
    return ""


def _rapidocr_text(path: Path) -> str:
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ModuleNotFoundError:
        try:
            from rapidocr import RapidOCR
        except ModuleNotFoundError:
            return ""

    try:
        engine = RapidOCR()
        result, _ = engine(str(path))
    except Exception:
        return ""
    if not result:
        return ""
    return "\n".join(item[1] for item in result if len(item) > 1 and item[1])


def _pytesseract_text(path: Path) -> str:
    try:
        import pytesseract
        from PIL import Image
    except ModuleNotFoundError:
        return ""

    try:
        return pytesseract.image_to_string(Image.open(path)).strip()
    except Exception:
        return ""

