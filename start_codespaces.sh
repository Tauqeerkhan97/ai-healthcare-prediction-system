#!/usr/bin/env bash
set -euo pipefail

if [ -z "${DATABASE_URL:-}" ]; then
  echo "ERROR: DATABASE_URL is not set."
  echo "Add DATABASE_URL as a GitHub Codespaces secret (Settings -> Secrets and variables -> Codespaces), then rebuild/restart the Codespace."
  exit 1
fi

export SECRET_KEY="${SECRET_KEY:-$(python -c 'import secrets; print(secrets.token_hex(32))')}"
export PYTHONPATH="backend"
export ARTIFACTS_DIR="artifacts"
export API_BASE_URL="http://127.0.0.1:8000"

cleanup() {
  if [ -n "${BACKEND_PID:-}" ]; then
    kill "$BACKEND_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "Starting FastAPI backend on port 8000..."
uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000 &
BACKEND_PID=$!

echo "Waiting for backend /health..."
for i in $(seq 1 30); do
  if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" >/dev/null 2>&1; then
    echo "Backend is ready!"
    break
  fi
  sleep 1
done

echo "Starting Streamlit dashboard on port 8501..."
exec streamlit run frontend/app.py --server.port 8501 --server.address 0.0.0.0
