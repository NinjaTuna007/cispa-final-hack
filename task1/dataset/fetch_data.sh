#!/usr/bin/env bash
# Fetch task1 (watermark localization) data from Hugging Face into this
# dataset/ directory.
#
#   train.jsonl / validation.jsonl / test.jsonl   ~31 MB   SprintML/watermark_localization
#
# These jsonl files are small enough to be committed to the repo, so you
# normally do NOT need this script — it exists for parity with the cluster and
# to refresh the data from source if needed.
#
# Requires: huggingface_hub CLI (`hf` or `huggingface-cli`).
#   pip install huggingface_hub   # or: uv pip install huggingface_hub

set -euo pipefail

DATASET_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HF_DATASET_REPO="SprintML/watermark_localization"

hf_cmd() {
  if command -v hf >/dev/null 2>&1; then
    hf "$@"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli "$@"
  else
    echo "Error: need 'hf' or 'huggingface-cli' on PATH (pip install huggingface_hub)." >&2
    exit 1
  fi
}

echo "Downloading ${HF_DATASET_REPO} jsonl into ${DATASET_DIR} (~31 MB)..."
hf_cmd download "$HF_DATASET_REPO" --repo-type dataset --include "*.jsonl" --local-dir "$DATASET_DIR"
echo "Done."
ls -lh "$DATASET_DIR"/*.jsonl
