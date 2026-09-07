#!/usr/bin/env bash
# Sobe a interface localmente. Sem etapa de build, sem dependências.
set -euo pipefail
PORT="${1:-5173}"
cd "$(dirname "$0")"
echo "Consulta MIMIC → http://localhost:${PORT}"
echo "Ctrl+C para parar."
python3 -m http.server "$PORT" --bind 127.0.0.1
