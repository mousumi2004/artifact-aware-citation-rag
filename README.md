# Artifact-Aware Citation-First Document RAG

[![Open benchmark in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mousumi2004/artifact-aware-citation-rag/blob/main/notebooks/colab_benchmark.ipynb)

This project is a fully local document RAG application for a small batch of PDFs.
It is designed to preserve document evidence instead of flattening PDFs into plain text.

The system will process PDFs into ordered artifacts:

- text blocks
- tables
- images and captions
- links, URLs, DOIs, and citations
- page numbers, bounding boxes, and reading order

The final app will retrieve evidence with citations, then answer questions only from the retrieved sources.

## RAG Pipeline

The project now follows a strict citation-first RAG flow:

1. Upload PDFs.
2. Read document content and artifacts with PyMuPDF plus parser hooks.
3. Split content with structure-aware semantic hierarchical chunking.
4. Create embeddings with Hugging Face `Qwen/Qwen3-Embedding-0.6B`.
5. Store vectors in a local persistent vector database.
6. Embed the user question and run vector similarity search.
7. Rerank top candidates with `Qwen/Qwen3-Reranker-0.6B`.
8. Generate the final cited answer with local Ollama `qwen3.5:2b`.
9. Validate evidence IDs and citations before showing the answer.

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

## GPU Benchmark

Use the Colab notebook to benchmark retrieval with a free GPU when Google Colab has one available:

[Open `notebooks/colab_benchmark.ipynb` in Google Colab](https://colab.research.google.com/github/mousumi2004/artifact-aware-citation-rag/blob/main/notebooks/colab_benchmark.ipynb)

## Current Status

The project supports PDF upload, Bronze/Silver/Gold storage, text and link artifact extraction, advanced chunking, Hugging Face Qwen embeddings, local vector search, Qwen reranking, Ollama Qwen generation, and citation validation.

For deployment options, see [docs/deployment.md](docs/deployment.md).

For free public backend hosting, see [docs/free-public-backend-hosting.md](docs/free-public-backend-hosting.md).

For the local advanced setup installed on this machine, see [docs/local-advanced-setup.md](docs/local-advanced-setup.md).
