#!/bin/sh
# Start the app on this computer: sh run.sh, then open http://localhost:8000
set -e
cd "$(dirname "$0")"
[ -f .env ] || { cp .env.example .env; echo "Created .env. Open it, choose a language model, then run this again."; exit 1; }
python3 -c 'import sys; sys.exit(sys.version_info < (3, 12))' || { echo "This needs Python 3.12 or newer. Get it from python.org, then run this again."; exit 1; }
[ -x .venv/bin/uvicorn ] || { python3 -m venv .venv; .venv/bin/pip install -q -r requirements.txt; }
set -a; . ./.env; set +a
exec .venv/bin/uvicorn app.main:app --port "${PORT:-8000}"
