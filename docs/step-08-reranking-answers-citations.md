# Step 8: Reranking, Answers, and Citations

## What This Step Means

Step 8 turns retrieved chunks into a grounded answer.

The system now:

- retrieves candidate child chunks
- reranks them
- assigns evidence IDs such as `E1`
- composes an answer only from evidence text
- validates that citations refer to supplied evidence
- shows evidence and retrieval diagnostics in the UI

## MVP Reranking

The current reranker is deterministic and local. It scores chunks by:

- query-token coverage
- exact phrase overlap
- presence of page metadata
- small length penalty

This is a demo-safe replacement for the future neural reranker:

```text
Qwen/Qwen3-Reranker-0.6B
```

## MVP Answer Generation

The current answer generator is extractive.

It does not invent new wording from a language model. Instead, it selects the strongest matching evidence sentences and appends citation IDs:

```text
Medical leave requests use the HR portal. [E1]
```

If no evidence overlaps the query, it refuses:

```text
I do not have enough evidence in the uploaded PDFs to answer that.
```

## Citation Validation

Every answer citation must refer to an evidence ID that was actually supplied.

The validator checks:

- citation objects
- inline IDs such as `[E1]`
- unknown evidence IDs

## UI Behavior

The Streamlit UI now shows:

- grounded answer
- evidence panel
- deterministic source metadata
- retrieval diagnostics

## Current Limits

This step does not yet use a local LLM for generation.

That is intentional for the MVP. The project now has the correct contract:

```text
query -> retrieved chunks -> reranked evidence -> validated answer
```

The future model can replace only the reranker and generator without rewriting ingestion, storage, chunking, or retrieval.

## Acceptance Criteria

Step 8 is complete when:

- reranking selects stronger evidence
- evidence IDs are generated
- answers include citations
- unsupported queries are refused
- citations validate against supplied evidence
- UI displays answer, evidence, and retrieval diagnostics
- tests pass

