# Local Advanced Setup

This machine now has the full local advanced stack installed inside `.venv`:

- Docling
- RapidOCR
- Transformers
- Torch
- Ollama
- `qwen3-embedding:0.6b`
- `qwen3.5:2b`

## Run With The Local Environment

```powershell
$env:PYTHONPATH='src'
.\.venv\Scripts\python -m streamlit run app.py --server.port 8501
```

## Verified

The Qwen embedding model returns 1024-dimensional vectors through Ollama.

The Qwen generation model is installed, but first CPU generation can be slow. The UI therefore keeps Ollama generation behind an explicit checkbox and uses the extractive citation-safe answer path by default.

## Public Hosting Note

Free public CPU hosts generally should use the default lightweight mode:

- PyMuPDF parser
- SQLite
- BM25
- dense fallback
- extractive citation-safe answer

The heavier Docling/OCR/Qwen pieces are best for local demos or paid/heavier hosting.
