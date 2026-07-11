# Step 6: Hierarchical Chunking

## What This Step Means

Step 6 converts extracted artifacts into chunks.

Artifacts are the raw evidence pieces:

- one text block
- one link
- one table
- one image proxy

Chunks are the units the retrieval system will search.

## Parent and Child Chunks

The project now creates two levels of chunks:

- parent chunks for broader context
- child chunks for precise retrieval

The normal search stage will use child chunks because they are smaller and more focused. When an answer is generated, the system can use the parent chunk to recover more surrounding context.

## Breadcrumb Context

Every chunk gets deterministic context before embedding:

```text
Document: doc_abc123
Section: Policy > Leave
Pages: 1-2
Artifact types: text, link

<chunk content>
```

This helps the embedding model understand short passages that contain words like "this", "it", or "the policy".

## Deterministic IDs

Chunk IDs are derived from:

- document ID
- chunk level
- chunker version
- ordered artifact IDs

That means unchanged documents produce the same chunk IDs across runs.

## Current Limits

This first chunker groups artifacts by document and section path. It does not yet use semantic breakpoints for very long sections.

That is intentional. We now have the reliable baseline needed for retrieval in Step 7.

## Acceptance Criteria

Step 6 is complete when:

- artifacts become parent chunks
- artifacts become child chunks
- child chunks point to their parent chunk
- chunk text includes breadcrumb context
- chunk IDs are deterministic
- chunks can be saved and loaded from SQLite
- tests pass

