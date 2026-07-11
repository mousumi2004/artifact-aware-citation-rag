# Deployment

## Current Deployment Status

This project is packaged as a Streamlit app.

It can run:

- locally on Windows
- inside a Python virtual environment
- inside Docker
- on a Streamlit-compatible hosting service

## Local Run

```powershell
.\scripts\setup_venv.ps1
.\scripts\run_app.ps1
```

Open:

```text
http://localhost:8501
```

## Docker Run

```powershell
docker build -t artifact-aware-rag .
docker run -p 8501:8501 artifact-aware-rag
```

Open:

```text
http://localhost:8501
```

## Optional Local Models

For the advanced local model path, install Ollama and run:

```powershell
ollama pull qwen3-embedding:0.6b
ollama pull qwen3.5:2b
```

Then restart the Streamlit app. The project will use the models when Ollama is available and fall back to deterministic local logic otherwise.

## Not Yet Publicly Deployed

The app is not yet deployed to a public URL because no hosting target, account, or credentials were provided.

The project is now deployable, but public deployment requires choosing a platform such as:

- Streamlit Community Cloud
- Render
- Railway
- Hugging Face Spaces
- a Docker-capable VM

