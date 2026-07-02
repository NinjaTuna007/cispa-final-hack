#!/usr/bin/env bash
# Fetch task2 (MGI) data + generative-model weights from Hugging Face into this
# dataset/ directory. All of these are gitignored and recreated by this script.
#
#   data/img_000.png .. img_899.png        ~258 MB  SprintML/MGI (dataset repo)
#   model/rar_xl.bin                        3.82 GB  yucornetto/RAR
#   model/maskgit-vqgan-imagenet-f16-256.bin 218 MB  fun-research/TiTok
#   model/rar.yaml                          (written locally; RAR-XL config)
#
# Usage:
#   ./fetch_data.sh                 # data + model weights (default, ~4.0 GB)
#   ./fetch_data.sh --data-only     # 900 reference images only
#   ./fetch_data.sh --model-only    # RAR-XL + tokenizer weights only
#
# Requires: huggingface_hub CLI (`hf` or `huggingface-cli`).
#   pip install huggingface_hub   # or: uv pip install huggingface_hub

set -euo pipefail

DATASET_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${DATASET_DIR}/data"
MODEL_DIR="${DATASET_DIR}/model"

HF_DATASET_REPO="SprintML/MGI"
HF_RAR_REPO="yucornetto/RAR"
HF_MASKGIT_REPO="fun-research/TiTok"
RAR_WEIGHT="rar_xl.bin"
TOKENIZER_WEIGHT="maskgit-vqgan-imagenet-f16-256.bin"

DO_DATA=1
DO_MODEL=1
for arg in "$@"; do
  case "$arg" in
    --data-only)  DO_MODEL=0 ;;
    --model-only) DO_DATA=0 ;;
    -h|--help)    awk 'NR>1 && /^#/{sub(/^# ?/,"");print;next} NR>1{exit}' "$0"; exit 0 ;;
    *) echo "Unknown argument: $arg" >&2; echo "Run $0 --help" >&2; exit 1 ;;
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
  local repo="$1" filename="$2" dest="$3"
  if [[ -f "${dest}/${filename}" ]]; then
    echo "Already present, skipping: ${dest}/${filename}"
    return 0
  fi
  mkdir -p "$dest"
  echo "Downloading ${repo}/${filename} -> ${dest}/"
  hf_cmd download "$repo" "$filename" --repo-type model --local-dir "$dest"
}

fetch_data() {
  if [[ -d "$DATA_DIR" ]] && [[ "$(ls "$DATA_DIR"/img_*.png 2>/dev/null | wc -l)" -ge 900 ]]; then
    echo "Dataset already present (${DATA_DIR}, 900 images)."
    return 0
  fi
  echo "Downloading reference images from ${HF_DATASET_REPO} (~258 MB)..."
  mkdir -p "$DATASET_DIR"
  hf_cmd download "$HF_DATASET_REPO" --repo-type dataset --include "data/*.png" --local-dir "$DATASET_DIR"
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

fetch_model() {
  echo "Fetching RAR-XL + MaskGIT-VQ weights into ${MODEL_DIR}/ (~4.0 GB)..."
  hf_download_file "$HF_RAR_REPO" "$RAR_WEIGHT" "$MODEL_DIR"
  hf_download_file "$HF_MASKGIT_REPO" "$TOKENIZER_WEIGHT" "$MODEL_DIR"
  write_rar_config
  echo "Weights:"
  ls -lh "${MODEL_DIR}/${RAR_WEIGHT}" "${MODEL_DIR}/${TOKENIZER_WEIGHT}" "${MODEL_DIR}/rar.yaml"
}

[[ "$DO_DATA"  -eq 1 ]] && fetch_data
[[ "$DO_MODEL" -eq 1 ]] && fetch_model
echo "Done."
