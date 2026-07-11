"""Project path helpers."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
BRONZE_DIR = DATA_DIR / "bronze"
SILVER_DIR = DATA_DIR / "silver"
GOLD_DIR = DATA_DIR / "gold"
SILVER_IMAGES_DIR = SILVER_DIR / "images"
SILVER_THUMBNAILS_DIR = SILVER_DIR / "page_thumbnails"
SILVER_TABLES_DIR = SILVER_DIR / "tables"


def ensure_data_dirs() -> None:
    """Create the standard Bronze/Silver/Gold directories."""

    for directory in (
        BRONZE_DIR,
        SILVER_DIR,
        GOLD_DIR,
        SILVER_IMAGES_DIR,
        SILVER_THUMBNAILS_DIR,
        SILVER_TABLES_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
