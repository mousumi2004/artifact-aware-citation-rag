# Project Roadmap

## Goal

Build an artifact-aware, citation-first RAG system for up to ten PDFs.

Unlike a basic PDF chatbot, this project preserves evidence:

- where each answer came from
- which page it came from
- which section it belonged to
- whether the evidence was text, table, image, or link
- how artifacts relate to nearby or linked artifacts

## The Project Has 8 Main Steps

### Step 1: Scope and Architecture Foundation

Decide exactly what the MVP will include, what it will postpone, and how the system will be divided.

Output:

- project roadmap
- architecture design
- data layout
- success criteria

### Step 2: Python Project Skeleton

Create the actual code structure.

Output:

- `pyproject.toml`
- `src/artifact_rag/`
- module files
- basic tests
- Streamlit entry point

### Step 3: PDF Intake and Fingerprinting

Accept PDFs, compute stable hashes, reject duplicates, and store original files unchanged.

Output:

- `doc_id`
- SHA-256 hash
- page count
- document metadata
- Bronze storage

### Step 4: Artifact Extraction

Extract meaningful evidence from each PDF.

Output:

- text blocks
- links
- images
- page thumbnails
- bounding boxes
- reading order

### Step 5: Canonical Storage

Store all extracted evidence in stable JSON and SQLite tables.

Output:

- canonical document JSON
- artifacts table
- links table
- images table
- relationships table

### Step 6: Hierarchical Chunking

Convert artifacts into parent and child chunks without losing provenance.

Output:

- atomic units
- parent chunks
- child chunks
- breadcrumb context
- table/image/link-aware chunks

### Step 7: Hybrid Retrieval

Search chunks with both exact lexical search and semantic search.

Output:

- SQLite FTS5 BM25 index
- dense embedding index
- Reciprocal Rank Fusion
- one-hop neighbor/link expansion

### Step 8: Reranking, Answers, UI, and Evaluation

Rerank candidates, generate grounded answers, validate citations, and show evidence in the UI.

Output:

- reranked evidence
- citation-validated answers
- Streamlit interface
- evidence panel
- small labelled evaluation set
- final result table

## MVP Decision

The first version will prioritize a reliable local demo.

That means:

- PDF-only input
- up to ten PDFs
- sequential processing
- no authentication
- no cloud APIs
- no Neo4j or GraphRAG
- no external URL crawling
- local storage with files and SQLite
- graceful fallback if optional local AI models are unavailable

The architecture will still be ready for Docling, Ollama, Qwen embeddings, Qwen reranking, and local answer generation.

