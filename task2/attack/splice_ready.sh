#!/usr/bin/env bash
# Splice any FINISHED variant arrays (present in the Modal volume) into v9 as
# lottery candidates. Idempotent: skips candidates already built. Run any time.
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/.." || exit 1        # task2/
LOT=submission/lottery; mkdir -p "$LOT"

# map: volume_array  block_lo  cand_name
MAP="
attack_nmv1_300.npy 600 nmv1
attack_nmv2_300.npy 600 nmv2
attack_nmv3_300.npy 600 nmv3
attack_nmv4_300.npy 600 nmv4
attack_nmv5_300.npy 600 nmv5
attack_gn_lotC600.npy 1500 gnC
attack_gn_lotE600.npy 1500 gnE
"
AVAIL=$(modal volume ls mgi-out 2>/dev/null)
echo "$MAP" | while read -r arr lo name; do
  [ -z "$arr" ] && continue
  [ -f "$LOT/cand_$name.npz" ] && continue                 # already built
  echo "$AVAIL" | grep -q "$arr" || { echo "not ready: $arr"; continue; }
  modal volume get mgi-out "$arr" /tmp/spl_$name.npy --force >/dev/null 2>&1 || continue
  uv run --with numpy python3 - "$lo" "/tmp/spl_$name.npy" "$LOT/cand_$name.npz" <<'PY'
import numpy as np, sys, os
lo=int(sys.argv[1]); arr=np.load(sys.argv[2]); out=sys.argv[3]
v9=np.load(os.path.join(os.path.dirname(out), "..", "submission_best.npz"))
im=v9["images"].copy(); im[lo:lo+300]=arr
np.savez_compressed(out, images=im, names=v9["names"])
print("built", os.path.basename(out))
PY
done
echo "queue now: $(ls $LOT/cand_*.npz 2>/dev/null | wc -l) candidates"
