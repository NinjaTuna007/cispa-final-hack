#!/usr/bin/env bash
# Recreate the cluster's per-task structure (uv envs + datasets + model weights)
# on a local machine. This mirrors SeeWeedZ/{watermark_localization,MGI,
# FL_Data_Reconstruction} into task{1,2,3}/{env,dataset}/.
#
# Small files (env lockfiles, templates, task1 jsonl) are committed to git.
# Everything heavy is gitignored and (re)created by the scripts this drives:
#   task{N}/env/setup_local.sh      -> builds .venv/ from uv.lock
#   task{N}/dataset/fetch_data.sh   -> downloads datasets (+ task2 model) from HF
#
# Usage:
#   ./setup_local.sh --envs     # build all three uv venvs
#   ./setup_local.sh --data     # fetch all datasets (NOT task2's 3.8 GB model)
#   ./setup_local.sh --model    # fetch task2 generative model weights (~4.0 GB)
#   ./setup_local.sh --all      # envs + data + model (everything)
#   ./setup_local.sh            # print this help + size guide, do nothing
#
# Approx download / build sizes:
#   envs   : task1 ~small, task2 ~a few hundred MB, task3 large (torch+CUDA)
#   data   : task1 ~31 MB (jsonl), task2 ~258 MB (PNGs), task3 ~1.3 GB (.pt)
#   model  : task2 ~4.0 GB (rar_xl.bin + maskgit tokenizer)
#
# Requires: uv (for --envs) and huggingface_hub CLI (for --data/--model).
#
# NOTE: The cluster repoints UV_CACHE_DIR / UV_PYTHON_INSTALL_DIR / HF_HOME /
# HUGGINGFACE_HUB_CACHE into shared team scratch (a JURECA quota workaround).
# Locally you do NOT need that — the default ~/.cache/uv and ~/.cache/huggingface
# are fine. Set those vars yourself only if you want a custom cache location.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASKS=(task1 task2 task3)

DO_ENVS=0 DO_DATA=0 DO_MODEL=0
if [[ $# -eq 0 ]]; then
  awk 'NR>1 && /^#/{sub(/^# ?/,"");print;next} NR>1{exit}' "$0"
  exit 0
fi
for arg in "$@"; do
  case "$arg" in
    --envs)  DO_ENVS=1 ;;
    --data)  DO_DATA=1 ;;
    --model) DO_MODEL=1 ;;
    --all)   DO_ENVS=1; DO_DATA=1; DO_MODEL=1 ;;
    -h|--help) awk 'NR>1 && /^#/{sub(/^# ?/,"");print;next} NR>1{exit}' "$0"; exit 0 ;;
    *) echo "Unknown argument: $arg" >&2; echo "Run $0 --help" >&2; exit 1 ;;
  esac
done

if [[ "$DO_DATA" -eq 1 ]]; then
  for t in "${TASKS[@]}"; do
    echo "==== [$t] fetch data ===="
    if [[ "$t" == "task2" ]]; then
      "${ROOT}/${t}/dataset/fetch_data.sh" --data-only
    else
      "${ROOT}/${t}/dataset/fetch_data.sh"
    fi
  done
fi

if [[ "$DO_MODEL" -eq 1 ]]; then
  echo "==== [task2] fetch model weights ===="
  "${ROOT}/task2/dataset/fetch_data.sh" --model-only
fi

if [[ "$DO_ENVS" -eq 1 ]]; then
  for t in "${TASKS[@]}"; do
    echo "==== [$t] build venv ===="
    "${ROOT}/${t}/env/setup_local.sh"
  done
fi

echo
echo "All requested steps complete."
