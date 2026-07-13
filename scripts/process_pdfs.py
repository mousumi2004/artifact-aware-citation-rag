from __future__ import annotations

import argparse
import json
from pathlib import Path

from artifact_rag.pipeline import process_bronze_directory, process_pdf


def main() -> None:
    parser = argparse.ArgumentParser(description="Process PDFs into the artifact-aware RAG index.")
    parser.add_argument("pdfs", nargs="*", help="PDF files to process. If omitted, reprocess data/bronze.")
    args = parser.parse_args()

    if args.pdfs:
        results = [process_pdf(Path(path), allow_existing=True) for path in args.pdfs]
    else:
        results = process_bronze_directory()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
