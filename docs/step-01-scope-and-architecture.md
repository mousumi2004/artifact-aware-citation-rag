# Step 1: Scope and Architecture Foundation

## What This Step Means

Before writing the main RAG pipeline, we lock the shape of the project.

This matters because the project has many tempting features:

- PDF parsing
- OCR
- tables
- images
- links
- citations
- embeddings
- reranking
- answer generation
- evaluation

If all of those are built at once, the project becomes hard to finish. Step 1 keeps the system focused.

## MVP Scope

The first version will support:

- PDF upload or local PDF selection
- up to ten PDFs
- approximately 300 total pages
- English-first text handling
- sequential PDF processing
- text, table, image, and link artifacts
- page-level provenance
- SQLite metadata
- Streamlit UI
- local-only operation

## Out of Scope for the First Version

The first version will not include:

- user authentication
- cloud APIs
- Neo4j
- full GraphRAG
- external URL crawling
- chat memory
- visual vector search
- ColPali or VisRAG
- multi-agent orchestration
- React/FastAPI split architecture

These can be future upgrades after the core pipeline works.

## Architecture

The target architecture is:

```text
PDF files
    |
    v
Validation and fingerprinting
    |
    v
Artifact extraction
    |
    v
Canonical artifact storage
    |
    v
Hierarchical chunking
    |
    v
BM25 + dense retrieval
    |
    v
RRF fusion + one-hop expansion
    |
    v
Reranking
    |
    v
Grounded answer with citations
```

## Data Layout

The project will use a Bronze/Silver/Gold layout:

```text
data/
  bronze/
    original PDFs
  silver/
    canonical JSON
    extracted images
    page thumbnails
    debug Markdown
  gold/
    chunks
    SQLite metadata
    embeddings
    index configuration
```

## Core Idea

The system will not convert each PDF into one large text file.

Instead, each PDF becomes an ordered set of artifacts. Every artifact keeps:

- document ID
- page number
- reading-order index
- bounding box
- section path
- artifact type
- raw content
- cleaned content

This is what makes the project stronger than a normal PDF chatbot.

## Step 1 Acceptance Criteria

Step 1 is complete when:

- the project roadmap exists
- the architecture is documented
- MVP scope is clear
- postponed features are clear
- the Bronze/Silver/Gold folders exist

