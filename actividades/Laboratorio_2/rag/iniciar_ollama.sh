#!/usr/bin/env bash
set -eu
sudo systemctl start ollama
curl -fsS http://localhost:11434/api/tags >/dev/null
ollama list
printf '\nDirección local para copiar: http://localhost:11434\n'
printf 'IP de red (requiere configuración de acceso): '; hostname -I
if [ -n "${OLLAMA_REMOTE_URL:-}" ]; then printf 'Dirección remota configurada: %s\n' "$OLLAMA_REMOTE_URL"; fi
