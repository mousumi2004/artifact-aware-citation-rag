"""Runtime capability detection for optional backends."""

from __future__ import annotations

import importlib.util

from artifact_rag.ollama_client import is_ollama_available


def capability_report() -> dict[str, bool]:
    """Report which advanced backends are available on this machine."""

    return {
        "pymupdf": _available("fitz"),
        "docling": _available("docling"),
        "rapidocr": _available("rapidocr_onnxruntime") or _available("rapidocr"),
        "pillow": _available("PIL"),
        "ollama": is_ollama_available(),
        "transformers": _available("transformers"),
        "torch": _available("torch"),
    }


def _available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None

