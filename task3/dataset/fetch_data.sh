#!/usr/bin/env bash
# Fetch task3 (FL Data Reconstruction) data from Hugging Face into this
# dataset/ directory. All of these are gitignored and recreated by this script.
#
#   models/model1.pt .. model12.pt        ~654 MB  SprintML/FL_Data_Reconstruction
#   gradients/model1.pt .. model12.pt     ~654 MB  SprintML/FL_Data_Reconstruction
#
# Requires: huggingface_hub CLI (`hf` or `huggingface-cli`).
#   pip install huggingface_hub   # or: uv pip install huggingface_hub

set -euo pipefail

DATASET_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HF_DATASET_REPO="SprintML/FL_Data_Reconstruction"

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

echo "Downloading ${HF_DATASET_REPO} (models/ + gradients/, ~1.3 GB) into ${DATASET_DIR}..."
hf_cmd download "$HF_DATASET_REPO" --repo-type dataset \
  --include "models/*" "gradients/*" \
  --local-dir "$DATASET_DIR"
echo "Done."
echo "models:    $(ls "$DATASET_DIR"/models 2>/dev/null | wc -l) files"
echo "gradients: $(ls "$DATASET_DIR"/gradients 2>/dev/null | wc -l) files"
