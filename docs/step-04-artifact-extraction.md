# Step 4: Artifact Extraction

## What This Step Means

Step 4 starts turning a PDF into evidence.

Instead of treating a PDF as one long text file, the system opens each page and extracts ordered artifacts. In this first extraction layer, the project captures:

- text blocks
- page number
- reading order
- normalized bounding box
- cleaned text
- visible URLs
- visible DOIs
- visible email addresses
- PDF hyperlink annotations

## Why This Matters

Every future answer must cite exact evidence. That is only possible if extracted content remembers where it came from.

For example, a text artifact stores:

- document ID
- page number
- order on the page
- bounding box
- raw content
- cleaned content

A link artifact stores:

- target text or URI
- source page
- source type, such as visible text or PDF annotation
- target type, such as external URL, DOI, email, or internal page

## Current Limits

This step does not yet fully process:

- tables as structured cell matrices
- embedded image bytes
- image captions
- page thumbnails
- Docling section hierarchy

Those are later enrichments. The important result of Step 4 is that the first artifact extraction path works and is tested.

## Acceptance Criteria

Step 4 is complete when:

- PyMuPDF can open a PDF
- text blocks become `Artifact` records
- bounding boxes are normalized
- visible URLs, DOIs, and emails become link artifacts
- PDF link annotations become link artifacts
- automated tests pass

