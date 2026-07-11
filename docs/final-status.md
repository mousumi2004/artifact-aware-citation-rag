# Final Project Status

## Implemented

The project now has an end-to-end local Streamlit MVP:

- PDF upload
- SHA-256 document fingerprinting
- duplicate detection
- Bronze/Silver/Gold storage layout
- PyMuPDF parsing
- text artifact extraction
- link, URL, DOI, and email artifact extraction
- PDF hyperlink annotation extraction
- page thumbnails
- embedded image extraction
- OCR hook for image artifacts when OCR backends are installed
- table artifact extraction when PyMuPDF table detection finds tables
- canonical JSON storage
- SQLite metadata storage
- parent-child chunking
- breadcrumb-enriched chunk text
- SQLite FTS5 BM25 retrieval
- optional Qwen/Ollama embedding index
- deterministic dense fallback retrieval
- Reciprocal Rank Fusion
- reranking fallback
- optional Ollama answer generation hook
- extractive grounded answer fallback
- evidence IDs
- citation validation
- evaluation helpers
- Streamlit UI
- Docker packaging
- local deployment scripts

## Advanced Backends

The code supports optional advanced backends:

- Docling adapter hook
- RapidOCR/Tesseract OCR hook
- Ollama `qwen3-embedding:0.6b`
- Ollama `qwen3.5:2b`
- Transformers/Torch path for future reranking experiments

These are optional because they require heavier installs and local model downloads.

## Not Publicly Deployed

The app is packaged and locally running, but it is not deployed to a public URL.

Reason:

- no hosting platform or credentials were provided
- this is a Streamlit/Python app, not a static website

The project can be deployed to:

- Streamlit Community Cloud
- Render
- Railway
- Hugging Face Spaces
- a Docker-capable server

## Current Verification

The automated test suite passes:

```text
22 passed
```

The local app responds at:

```text
http://localhost:8501
```

## Remaining Research-Grade Upgrades

The code now has hooks for the full specification, but the following still need real backend/model installation and corpus testing:

- full Docling-first structure reconciliation
- robust OCR for scanned documents
- high-quality table cell normalization across many PDFs
- image-caption association with visual inspection
- Qwen3 reranker through Transformers
- labelled 24-question evaluation dataset filled with real expected chunk IDs
- public hosted deployment

