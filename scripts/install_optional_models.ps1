Write-Host "Installing optional Python backends..."
.\.venv\Scripts\python -m pip install -r requirements-optional.txt

Write-Host "If Ollama is installed, pull the local models with:"
Write-Host "ollama pull qwen3-embedding:0.6b"
Write-Host "ollama pull qwen3.5:2b"

