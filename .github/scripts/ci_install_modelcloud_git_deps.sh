#!/usr/bin/env bash
set -euo pipefail

packages=(pypcre logbar evalution)
urls=(
  "${PYPCRE_GIT_URL:?PYPCRE_GIT_URL is required}"
  "${LOGBAR_GIT_URL:?LOGBAR_GIT_URL is required}"
  "${EVALUTION_GIT_URL:?EVALUTION_GIT_URL is required}"
)

echo "===== remove ModelCloud git deps if installed ====="
uv pip uninstall "${packages[@]}" || true

echo "===== install ModelCloud git deps ====="
printf '  - %s\n' "${urls[@]}"
uv pip install --torch-backend cu132 "${urls[@]}"
