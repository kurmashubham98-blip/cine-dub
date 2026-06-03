#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=== cine-dub ==="

# Load API keys from .env
if [ -f "$DIR/.env" ]; then
    set -a
    . "$DIR/.env"
    set +a
    # Re-export LD_LIBRARY_PATH with a default if unset
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
fi

# Add CUDA runtime libs to path (for onnxruntime-gpu)
if [ -d "$DIR/backend/.venv" ]; then
    CUDA_LIBS=$(find "$DIR/backend/.venv" -type d -name lib -path "*/nvidia/*" | tr '\n' ':')
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:$CUDA_LIBS"
fi

cd "$DIR/backend"
source .venv/bin/activate
exec uvicorn app.main:app --host "${CINE_HOST:-0.0.0.0}" --port "${CINE_PORT:-8765}"
