# Free Public Backend Hosting

## Best Free Option: Hugging Face Spaces

This project is a Streamlit backend app, so the best free public host is Hugging Face Spaces.

Steps:

1. Create a free Hugging Face account.
2. Create a new Space.
3. Choose:
   - SDK: Streamlit
   - Visibility: Public
   - Hardware: CPU basic
4. Upload or push these files:
   - `app.py`
   - `requirements.txt`
   - `src/`
   - `.streamlit/config.toml`
   - `huggingface_space_README.md` renamed to `README.md`
5. The Space will run:

```text
streamlit run app.py
```

## What Works On Free CPU Hosting

- PDF upload
- PyMuPDF extraction
- SQLite storage
- parent-child chunking
- BM25 retrieval
- dense fallback retrieval
- reranking fallback
- grounded extractive answers
- citation validation

## What Needs Local Machine Or Paid Runtime

- Ollama `qwen3-embedding:0.6b`
- Ollama `qwen3.5:2b`
- large Docling/OCR workloads
- GPU reranking through Transformers

Those features are optional hooks in the code. The app still works without them.

## Streamlit Community Cloud

This repository is also compatible with Streamlit Community Cloud.

Use:

```text
Main file path: app.py
Python version: 3.11
```

## Render/Railway

Use:

```text
Build command: pip install -r requirements.txt
Start command: streamlit run app.py --server.address 0.0.0.0 --server.port $PORT
```

