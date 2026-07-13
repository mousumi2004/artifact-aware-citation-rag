---
title: Artifact-Aware Citation RAG
emoji: 📄
colorFrom: teal
colorTo: green
sdk: streamlit
sdk_version: 1.59.1
app_file: app.py
pinned: false
license: mit
---

# Artifact-Aware Citation-First Document RAG

Upload PDFs, extract provenance-preserving artifacts, build parent-child chunks, retrieve with hybrid search, and answer with validated citations.

## Free Hosting Notes

This app is ready for Hugging Face Spaces with the Streamlit SDK.

Required files:

- `app.py`
- `requirements.txt`
- `src/artifact_rag/`
- `.streamlit/config.toml`

Optional model backends such as Ollama/Qwen are disabled on basic Spaces unless you configure external model services or a paid GPU/runtime.

