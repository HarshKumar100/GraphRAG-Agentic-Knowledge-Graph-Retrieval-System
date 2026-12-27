#!/bin/sh
set -e

HOST="${FALKORDB_HOST:-}"

if [ -z "$HOST" ] || [ "$HOST" = "localhost" ] || [ "$HOST" = "127.0.0.1" ]; then
  echo "[Entrypoint] Starting embedded FalkorDB on 127.0.0.1:6379 (maxmemory=128mb, allkeys-lru, no persistence)..."
  redis-server \
    --bind 127.0.0.1 \
    --port 6379 \
    --protected-mode yes \
    --maxmemory 128mb \
    --maxmemory-policy allkeys-lru \
    --save "" \
    --appendonly no \
    --dir /tmp \
    --loadmodule /usr/local/lib/falkordb.so \
    --daemonize yes \
    --logfile /tmp/falkordb.log

  # Wait up to 5 seconds for embedded FalkorDB to listen on 127.0.0.1:6379
  python -c "
import socket, time, sys
for _ in range(50):
    try:
        with socket.create_connection(('127.0.0.1', 6379), timeout=0.5):
            print('[Entrypoint] Embedded FalkorDB is ready on 127.0.0.1:6379')
            sys.exit(0)
    except OSError:
        time.sleep(0.1)
print('[Entrypoint] WARNING: Embedded FalkorDB did not respond within 5s (backend will retry lazily)')
"
else
  echo "[Entrypoint] Cloud FalkorDB configured ($HOST) — skipping embedded FalkorDB."
fi

exec python backend/api_server.py
