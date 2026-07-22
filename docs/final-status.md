# Final Project Status

## Implemented

The project now follows the strict diagram-style RAG pipeline:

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
- structure-aware semantic hierarchical chunking
- breadcrumb-enriched chunk text
- SQLite FTS5 BM25 retrieval
- Hugging Face Qwen bi-encoder embeddings with `Qwen/Qwen3-Embedding-0.6B`
- local persistent vector database
- vector similarity search for top_k1 candidates
- Reciprocal Rank Fusion
- Hugging Face Qwen cross-encoder reranking with `Qwen/Qwen3-Reranker-0.6B`
- top_k2 reranked evidence selection
- required Ollama Qwen generation with `qwen3.5:2b`
- evidence IDs
- citation validation
- evaluation helpers
- Streamlit UI
- Docker packaging
- local deployment scripts

## Strict Diagram Components

The main project pipeline is:

```text
PDF upload
-> document loader/parser
-> advanced semantic hierarchical text splitter
-> Hugging Face Qwen bi-encoder
-> local vector database
-> question embedding
-> similarity search top_k1
-> Hugging Face Qwen cross-encoder reranker top_k2
-> Ollama Qwen LLM generator
-> citation-validated answer
```

The model choices are:

- Bi-encoder: `Qwen/Qwen3-Embedding-0.6B`
- Cross-encoder reranker: `Qwen/Qwen3-Reranker-0.6B`
- Generator: Ollama `qwen3.5:2b`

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
31 passed
```

The local app responds at:

```text
http://localhost:8501
```

## Remaining Deployment Work

The core local project pipeline is implemented. Public deployment still requires a public Python hosting account/session such as Hugging Face Spaces, Streamlit Community Cloud, Render, or Railway.

The public static showcase page exists, but the full Streamlit/Python backend still needs hosting credentials or a logged-in hosting workflow to publish publicly.
