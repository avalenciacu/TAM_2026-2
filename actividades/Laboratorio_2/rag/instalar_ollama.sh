#!/usr/bin/env bash
set -eu
curl -fsSL https://ollama.com/install.sh | sh
sudo systemctl enable --now ollama
ollama pull llama3.2:1b
ollama pull nomic-embed-text
