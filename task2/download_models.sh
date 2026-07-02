#!/usr/bin/env bash
# Fetch task2 generative-model weights from Hugging Face into dataset/model/.
#
# Reference images (900 PNGs, ~258 MB) live in dataset/data/ and are already
# committed to this repo — you do not need to download them unless that folder
# is missing (use --with-dataset).
#
# Model weights (~4.0 GB total, gitignored):
#   rar_xl.bin                              3.82 GB  yucornetto/RAR
#   maskgit-vqgan-imagenet-f16-256.bin      218 MB   fun-research/TiTok
#
# Usage:
#   ./download_models.sh              # weights only (default)
#   ./download_models.sh --with-dataset
#
# Requires: huggingface_hub CLI (`hf` or `huggingface-cli`). Install with:
#   pip install huggingface_hub
#   # or: uv pip install huggingface_hub

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="${ROOT}/dataset/model"
DATA_DIR="${ROOT}/dataset/data"

HF_RAR_REPO="yucornetto/RAR"
HF_MASKGIT_REPO="fun-research/TiTok"
RAR_WEIGHT="rar_xl.bin"
TOKENIZER_WEIGHT="maskgit-vqgan-imagenet-f16-256.bin"
HF_DATASET_REPO="SprintML/MGI"

WITH_DATASET=0
for arg in "$@"; do
  case "$arg" in
    --with-dataset) WITH_DATASET=1 ;;
    -h|--help)
      sed -n '2,18p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg" >&2
      echo "Run $0 --help" >&2
      exit 1
      ;;
  esac
done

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

hf_download_file() {
  local repo="$1"
  local filename="$2"
  local dest="$3"
  local repo_type="${4:-model}"

  if [[ -f "${dest}/${filename}" ]]; then
    echo "Already present, skipping: ${dest}/${filename}"
    return 0
  fi

  mkdir -p "$dest"
  echo "Downloading ${repo}/${filename} -> ${dest}/"
  hf_cmd download "$repo" "$filename" --repo-type "$repo_type" --local-dir "$dest"
}

write_rar_config() {
  local config_path="${MODEL_DIR}/rar.yaml"
  if [[ -f "$config_path" ]]; then
    echo "Config already present: ${config_path}"
    return 0
  fi

  mkdir -p "$MODEL_DIR"
  cat >"$config_path" <<'EOF'
experiment:
    generator_checkpoint: ""

model:
    vq_model:
        codebook_size: 1024
        token_size: 256
        num_latent_tokens: 256
        finetune_decoder: False
        pretrained_tokenizer_weight: ""

    generator:
        hidden_size: 1280
        num_hidden_layers: 32
        num_attention_heads: 16
        intermediate_size: 5120
        dropout: 0.1
        attn_drop: 0.1
        class_label_dropout: 0.1
        image_seq_len: 256
        condition_num_classes: 1000
        use_checkpoint: False
EOF
  echo "Wrote ${config_path}"
}

download_dataset_if_requested() {
  if [[ "$WITH_DATASET" -ne 1 ]]; then
    return 0
  fi

  if [[ -d "$DATA_DIR" ]] && [[ "$(find "$DATA_DIR" -maxdepth 1 -name 'img_*.png' | wc -l)" -ge 900 ]]; then
    echo "Dataset already present (${DATA_DIR}, 900 images)."
    return 0
  fi

  echo "Downloading reference images from ${HF_DATASET_REPO} (~258 MB)..."
  mkdir -p "${ROOT}/dataset"
  hf_cmd download "$HF_DATASET_REPO" \
    --repo-type dataset \
    --include "data/*.png" \
    --local-dir "${ROOT}/dataset"
}

main() {
  download_dataset_if_requested

  echo "Fetching RAR-XL + MaskGIT-VQ weights into ${MODEL_DIR}/ (~4.0 GB)..."
  hf_download_file "$HF_RAR_REPO" "$RAR_WEIGHT" "$MODEL_DIR" model
  hf_download_file "$HF_MASKGIT_REPO" "$TOKENIZER_WEIGHT" "$MODEL_DIR" model
  write_rar_config

  echo
  echo "Done. Weights:"
  ls -lh "${MODEL_DIR}/${RAR_WEIGHT}" "${MODEL_DIR}/${TOKENIZER_WEIGHT}" "${MODEL_DIR}/rar.yaml"
}

main "$@"
