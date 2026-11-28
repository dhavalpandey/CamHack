#!/usr/bin/env bash
# Echo X: one-command start on macOS / Linux.
#   ./start.sh          backend (port 8000) + frontend with HTTPS (port 5173, phones can join)
#   ./start.sh laptop   build the frontend and serve everything from http://localhost:8000
#   ./start.sh test     run the backend test suite
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(pwd)"

PY=""
for c in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)'; then PY="$c"; break; fi
done
[ -z "$PY" ] && { echo "Python 3.9+ is required (macOS: brew install python@3.12)"; exit 1; }
command -v npm >/dev/null 2>&1 || { echo "Node.js 18+ is required (macOS: brew install node)"; exit 1; }

if [ ! -x backend/.venv/bin/python ]; then
  echo "==> Creating Python virtual environment with $PY"
  "$PY" -m venv backend/.venv
fi
echo "==> Installing Python packages"
backend/.venv/bin/pip install -q --upgrade pip
backend/.venv/bin/pip install -q -r backend/requirements-dev.txt
if [ ! -d frontend/node_modules ]; then
  echo "==> Installing frontend packages"
  (cd frontend && npm install --no-fund --no-audit)
fi

MODE="${1:-dev}"
if [ "$MODE" = "test" ]; then
  cd backend && exec .venv/bin/python -m pytest -q
fi

if [ "$MODE" = "laptop" ]; then
  (cd frontend && npm run build)
  echo
  echo "==> Open http://localhost:8000"
  cd backend && exec .venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
fi

cleanup() { kill "${BACKEND_PID:-}" 2>/dev/null || true; }
trap cleanup EXIT INT TERM
(cd backend && exec .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000) &
BACKEND_PID=$!
sleep 2
IP="$(ipconfig getifaddr en0 2>/dev/null || hostname -I 2>/dev/null | awk '{print $1}' || echo localhost)"
echo
echo "=================================================================="
echo " Echo X is running"
echo "   On this laptop:   https://localhost:5173"
echo "   On phones (same Wi-Fi):  https://${IP}:5173"
echo " The certificate is self-signed: tap 'Advanced' -> 'Proceed' once."
echo " Phones need HTTPS for the microphone and GPS, which is why."
echo "=================================================================="
echo
cd frontend && HTTPS=1 npm run dev
