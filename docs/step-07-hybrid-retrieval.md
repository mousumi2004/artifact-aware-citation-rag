# Step 7: Hybrid Retrieval

## What This Step Means

Step 7 makes chunks searchable.

The system now searches child chunks in two ways:

- BM25 keyword search with SQLite FTS5
- lightweight local dense-style search using deterministic token vectors

The two rankings are combined with Reciprocal Rank Fusion.

## Why Hybrid Search Matters

BM25 is good for exact evidence:

- names
- acronyms
- dates
- URLs
- policy numbers
- DOI strings

Dense-style retrieval is useful for broader overlap in meaning and context. The current dense implementation is a local fallback so the project works immediately on this laptop. Later, Qwen embeddings can replace it without changing the retrieval pipeline.

## Reciprocal Rank Fusion

The project combines rankings using:

```text
score = sum(1 / (60 + rank))
```

This avoids directly mixing BM25 scores and dense scores, because those scores use different scales.

## Current Search Flow

```text
query
  |
  +--> BM25 top candidates
  |
  +--> dense fallback top candidates
  |
  v
Reciprocal Rank Fusion
  |
  v
ranked child chunks
```

## Current Limits

The dense fallback is not a neural embedding model yet. It is intentionally simple and deterministic for the MVP.

The next upgrade is to plug in:

```text
qwen3-embedding:0.6b
```

through the same retrieval interface.

## Acceptance Criteria

Step 7 is complete when:

- child chunks are indexed with SQLite FTS5
- BM25 search returns exact matches
- dense fallback search returns token-overlap matches
- RRF combines both rankings
- search results include BM25, dense, and RRF rank metadata
- the Streamlit UI can run retrieval queries
- tests pass

