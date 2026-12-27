#!/bin/sh
# Container entrypoint: bundled practice simulator (internal only) + our server.
set -e
python sim/service.py --port 8765 --db /tmp/practice.sqlite3 &
exec python -m uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8080}" --proxy-headers --forwarded-allow-ips="*"
