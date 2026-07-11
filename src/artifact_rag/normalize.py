"""Conservative text normalization."""

from __future__ import annotations

import re
import unicodedata


LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
}


def clean_text(text: str) -> str:
    """Clean text for retrieval without destroying evidence."""

    value = unicodedata.normalize("NFKC", text)
    for source, replacement in LIGATURES.items():
        value = value.replace(source, replacement)
    value = value.replace("\u00ad", "")
    value = re.sub(r"(\w)-\n(\w)", r"\1\2", value)
    value = re.sub(r"[ \t\r\f\v]+", " ", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()

