# Step 5: Canonical Storage

## What This Step Means

Step 5 gives the project durable memory.

After Step 4, extracted artifacts existed only as Python objects. Step 5 saves them in two places:

- Silver canonical JSON for inspection and reproducibility
- Gold SQLite metadata for querying, retrieval, and citations

## Why This Matters

The final RAG system must be able to answer:

- Which document did this answer come from?
- Which page?
- Which artifact?
- Was it text, link, image, or table?
- What was the bounding box?
- What link target or citation was extracted?

Those questions require structured storage.

## Storage Outputs

For each processed document, the system can now create:

```text
data/silver/<doc_id>.canonical.json
data/gold/metadata.sqlite
```

## SQLite Tables

The current SQLite schema includes:

- `documents`
- `artifacts`
- `links`
- `edges`
- `chunks`

`edges` and `chunks` are created now so later steps can fill them without changing the database shape.

## Current Limits

The current storage layer saves first-pass text and link artifacts.

Later steps will add:

- table-specific artifacts
- image asset metadata
- parent and child chunks
- retrieval indexes
- citation evidence records

## Acceptance Criteria

Step 5 is complete when:

- canonical JSON can be saved and loaded
- SQLite tables can be initialized
- documents can be stored
- artifacts can be reloaded in reading order
- link artifacts are also represented in the `links` table
- tests pass

