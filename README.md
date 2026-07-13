# Artifact-Aware Citation-First Document RAG

This project is a fully local document RAG application for a small batch of PDFs.
It is designed to preserve document evidence instead of flattening PDFs into plain text.

The system will process PDFs into ordered artifacts:

- text blocks
- tables
- images and captions
- links, URLs, DOIs, and citations
- page numbers, bounding boxes, and reading order

The final app will retrieve evidence with citations, then answer questions only from the retrieved sources.

## Build Strategy

We will build this project step by step:

1. Lock the MVP scope and architecture.
2. Create the Python project skeleton.
3. Implement PDF validation and document fingerprinting.
4. Extract first-pass text and link artifacts with page/order/bounding-box metadata.
5. Store canonical artifacts in Silver JSON and Gold SQLite.
6. Build deterministic parent-child chunks with breadcrumb context.
7. Add hybrid retrieval with SQLite BM25, dense fallback, and RRF fusion.
8. Add reranking, grounded answers, validated citations, UI, and evaluation.

The first runnable version will be demo-safe: it will work locally with graceful fallbacks, while keeping the architecture ready for Docling, Ollama embeddings, Qwen reranking, and local generation.

This workspace currently runs on Python 3.10, so the code is kept Python 3.10-compatible.

## Run

```powershell
$env:PYTHONPATH='src'
python -m streamlit run app.py --server.port 8501
```

Then open:

```text
http://localhost:8501
```

## Current MVP Status

The project currently supports PDF upload, Bronze/Silver/Gold storage, text and link artifact extraction, parent-child chunking, hybrid retrieval, reranking, extractive grounded answers, and citation validation.

For deployment options, see [docs/deployment.md](docs/deployment.md).

For free public backend hosting, see [docs/free-public-backend-hosting.md](docs/free-public-backend-hosting.md).

For the local advanced setup installed on this machine, see [docs/local-advanced-setup.md](docs/local-advanced-setup.md).
