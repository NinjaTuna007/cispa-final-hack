#!/usr/bin/env bash
# Generate diverse blind-lottery candidates for Task 2 and splice each into the
# current best (submission_v9.npz, 0.9194). Each candidate changes ONE block so
# it's a clean lottery ticket. Writes submission/lottery/cand_*.npz.
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")"                     # attack/
ROOT=".."                                # task2/
LOT="$ROOT/submission/lottery"
mkdir -p "$LOT"

echo "[gen] regenerating EVA-02 classes (best single classifier)"
modal run modal_attack.py::predict_classes_clf --model-name "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k" >/tmp/gen_eva.log 2>&1

echo "[gen] launching N->M and G->N variants in parallel"
# N->M variants under EVA-02: vary eps/temp/steps/mse_lambda/lr (most improvable block)
modal run modal_attack.py::attack_block --src-lo 300 --direction up --clf 1 --tag nmv1 --steps 360 --eps 0.14 --mse-lambda 0.4 --lr 0.012 --temp 0.7 >/tmp/g_nmv1.log 2>&1 &
modal run modal_attack.py::attack_block --src-lo 300 --direction up --clf 1 --tag nmv2 --steps 300 --eps 0.10 --mse-lambda 0.8 --lr 0.012 --temp 0.5 >/tmp/g_nmv2.log 2>&1 &
modal run modal_attack.py::attack_block --src-lo 300 --direction up --clf 1 --tag nmv3 --steps 300 --eps 0.10 --mse-lambda 0.8 --lr 0.012 --temp 1.0 >/tmp/g_nmv3.log 2>&1 &
modal run modal_attack.py::attack_block --src-lo 300 --direction up --clf 1 --tag nmv4 --steps 400 --eps 0.16 --mse-lambda 0.3 --lr 0.015 --temp 0.7 >/tmp/g_nmv4.log 2>&1 &
modal run modal_attack.py::attack_block --src-lo 300 --direction up --clf 1 --tag nmv5 --steps 300 --eps 0.09 --mse-lambda 1.2 --lr 0.010 --temp 0.7 >/tmp/g_nmv5.log 2>&1 &
# aggressive G->N (needs high L_A) — the two variants lost to session teardown
modal run modal_attack.py::attack_g --direction gn --clf 1 --out-tag lotC --steps 260 --eps 0.16 --mse-lambda 0.45 --target-lrec 0.026 --target-lq 3.2 --w-rec 650 --delta-hi -18 --w-delta 1.4 >/tmp/g_gnC.log 2>&1 &
modal run modal_attack.py::attack_g --direction gn --clf 1 --out-tag lotE --steps 260 --eps 0.18 --mse-lambda 0.35 --target-lrec 0.030 --target-lq 3.5 --w-rec 750 --delta-hi -28 --w-delta 1.8 >/tmp/g_gnE.log 2>&1 &
wait
echo "[gen] all variants done; splicing into v9"

splice() {  # $1=volume_array  $2=block_lo  $3=cand_name
  modal volume get mgi-out "$1" /tmp/spl_$3.npy --force >/dev/null 2>&1 || return
  uv run --with numpy python3 - "$2" "/tmp/spl_$3.npy" "$LOT/cand_$3.npz" <<'PY'
import numpy as np, sys
lo=int(sys.argv[1]); arr=np.load(sys.argv[2]); out=sys.argv[3]
v9=np.load(f"{__import__('os').path.dirname(out)}/../submission_v9.npz")
im=v9["images"].copy(); im[lo:lo+300]=arr
np.savez_compressed(out, images=im, names=v9["names"])
print("wrote", out)
PY
}
splice attack_nmv1_300.npy 600  nmv1
splice attack_nmv2_300.npy 600  nmv2
splice attack_nmv3_300.npy 600  nmv3
splice attack_nmv4_300.npy 600  nmv4
splice attack_nmv5_300.npy 600  nmv5
splice attack_gn_lotC600.npy 1500 gnC
splice attack_gn_lotE600.npy 1500 gnE
echo "[gen] DONE. queue:"; ls "$LOT"
