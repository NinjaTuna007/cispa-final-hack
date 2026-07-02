"""
Local orchestrator for the MGI Stage-2 likelihood attack.

Pipeline:
  1. predict_classes  (3 parallel GPUs)  -> c* per reference image
  2. calibrate                            -> baseline CPD Delta M/N/G separation
  3. attack_block  M->N (down) and N->M (up) in parallel
  4. reconstruct    M->G, N->G via A(x)   (reproduces sub-69's winning blocks)
  5. assemble submission.npz              (G->M, G->N left as-is for now)

Run:  modal run run_attack.py   (uses the app defined in modal_attack.py)
or:   python run_attack.py      (uses .remote() against the deployed app)
"""
import numpy as np
import modal

import modal_attack as M

BLOCKS = [("M","N"),("M","G"),("N","M"),("N","G"),("G","M"),("G","N")]
SRC = {"M": 0, "N": 300, "G": 600}


def load_cstar():
    fn = M.predict_classes  # noqa
    # run 3 ranges in parallel
    calls = [M.predict_classes.spawn(lo, lo+300) for lo in (0, 300, 600)]
    parts = [c.get() for c in calls]
    cstar = np.concatenate([np.array(p, np.int64) for p in parts])
    np.save("cstar.npy", cstar)
    print("c* saved:", cstar[:5], "...", cstar.shape)
    return cstar


def main():
    cstar = load_cstar()
    # calibrate
    calib = M.calibrate.remote(cstar.tolist())
    delta = np.array(calib["delta"])
    print("M mean", delta[:300].mean(), "N mean", delta[300:600].mean(), "G mean", delta[600:900].mean())

    # attacks (parallel)
    a_mn = M.attack_block.spawn(SRC["M"], cstar[0:300].tolist(), "down")     # M->N
    a_nm = M.attack_block.spawn(SRC["N"], cstar[300:600].tolist(), "up")     # N->M
    fn_mn = a_mn.get(); fn_nm = a_nm.get()
    print("attack outputs:", fn_mn, fn_nm)


if __name__ == "__main__":
    main()
