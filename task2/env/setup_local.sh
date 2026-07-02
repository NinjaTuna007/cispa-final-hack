#!/usr/bin/env bash
# Recreate this task's Python environment locally with uv.
#
# Mirrors the cluster uv-project (SeeWeedZ/<task>) from the committed
# pyproject.toml + uv.lock in this directory. Builds .venv/ here (gitignored).
#
# NOTE ON WHEELS: uv resolves from the lockfile for YOUR platform. On Linux this
# pulls the CUDA-enabled torch build (as on the cluster). Byte-for-byte parity
# with the cluster GPU venv is neither guaranteed nor required. If the lockfile
# cannot resolve on your platform, the script falls back to a fresh (unpinned)
# install from ../dataset/requirements.txt.
#
# Usage:   ./setup_local.sh
# Requires: uv  ->  curl -LsSf https://astral.sh/uv/install.sh | sh

set -euo pipefail

ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASK="$(basename "$(dirname "$ENV_DIR")")"
REQ="${ENV_DIR}/../dataset/requirements.txt"
cd "$ENV_DIR"

if ! command -v uv >/dev/null 2>&1; then
  echo "Error: 'uv' not found on PATH." >&2
  echo "Install: curl -LsSf https://astral.sh/uv/install.sh | sh && source \$HOME/.local/bin/env" >&2
  exit 1
fi

echo "[$TASK] Building .venv from uv.lock in ${ENV_DIR} ..."
if uv sync; then
  echo "[$TASK] Synced from lockfile (reproducible)."
else
  echo "[$TASK] Lockfile did not resolve for this platform; falling back to ${REQ}." >&2
  if [[ ! -f "$REQ" ]]; then
    echo "[$TASK] ERROR: fallback requirements not found at ${REQ}" >&2
    exit 1
  fi
  uv venv -p 3.12 .venv
  uv pip install --python "${ENV_DIR}/.venv/bin/python" -r "$REQ"
  echo "[$TASK] Installed from requirements.txt (fresh resolve, unpinned)."
fi

echo
echo "[$TASK] Done. Activate with:"
echo "  source ${ENV_DIR}/.venv/bin/activate"
