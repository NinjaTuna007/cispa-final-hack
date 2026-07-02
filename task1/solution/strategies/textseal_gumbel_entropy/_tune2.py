#!/usr/bin/env python3
"""Refinement: fine H / gate-margin t0 / power exponent for the sqrt(H) winner,
plus train + train-val-pooled sanity to guard against validation overfit.
GPU-free."""
from __future__ import annotations

import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOLUTION_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, SOLUTION_DIR)

import wm_detect_entropy as we                       # noqa: E402
from common import data, metric, entropy             # noqa: E402
from _tune import precompute                         # noqa: E402

BASELINE_VAL = 0.2336
BASELINE_TRAIN = 0.1354


def z_docs(docs, power=0.5, h=22, t0=0.5, gate_lo_pct=None):
    """Pooled (z, y) for w = H^power, optional hard low-entropy gate below a
    per-doc percentile (gate_lo_pct)."""
    Zs, Ys = [], []
    for d in docs:
        fH = np.power(np.maximum(d["H"], 0.0), power)
        if gate_lo_pct is not None:
            thr = np.percentile(d["H"], gate_lo_pct)
            fH = np.where(d["H"] >= thr, fH, 0.0)
        zg = we.weighted_gated_center_z(d["sg"], d["mg"], fH, we.THETA_GUMBEL, h, t0)
        zt = we.weighted_gated_center_z(d["st"], d["mt"], fH, we.THETA_TEXTSEAL, h, t0)
        Zs.append(np.maximum(zg, zt)); Ys.append(d["y"])
    return np.concatenate(Zs), np.concatenate(Ys)


def tpr(docs, **kw):
    z, y = z_docs(docs, **kw)
    return metric.tpr_at_fpr(z, y, 0.001)


def main():
    t0 = time.time()
    val, _ = precompute("validation")
    tr, _ = precompute("train")
    print(f"precomputed val+train in {time.time()-t0:.1f}s\n")

    print("=== fine H sweep, w=sqrt(H), t0=0.5  (val | train | pooled) ===")
    best = (-1, None)
    for h in range(16, 33):
        v = tpr(val, power=0.5, h=h)
        t = tpr(tr, power=0.5, h=h)
        # pooled train+val
        zc = np.concatenate([z_docs(val, h=h)[0], z_docs(tr, h=h)[0]])
        yc = np.concatenate([z_docs(val, h=h)[1], z_docs(tr, h=h)[1]])
        p = metric.tpr_at_fpr(zc, yc, 0.001)
        mark = " *" if v > best[0] else ""
        if v > best[0]:
            best = (v, h)
        print(f"  H={h:2d}: val={v:.4f}  train={t:.4f}  pooled={p:.4f}{mark}")
    print(f"  -> best val H={best[1]} ({best[0]:.4f})\n")

    hb = best[1]
    print(f"=== gate margin t0 sweep at H={hb}, w=sqrt(H) (val) ===")
    for t0v in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5):
        print(f"  t0={t0v:.2f}: val={tpr(val, power=0.5, h=hb, t0=t0v):.4f}  "
              f"train={tpr(tr, power=0.5, h=hb, t0=t0v):.4f}")

    print(f"\n=== power exponent sweep at H={hb}, t0=0.5 (val | train) ===")
    for pw in (0.25, 0.33, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.5, 2.0):
        print(f"  H^{pw:<4}: val={tpr(val, power=pw, h=hb):.4f}  "
              f"train={tpr(tr, power=pw, h=hb):.4f}")

    print(f"\n=== sqrt(H) + hard low-entropy gate below per-doc pXX, H={hb} (val|train) ===")
    for g in (None, 5, 10, 15, 20, 25, 30):
        print(f"  gate p{str(g):>4}: val={tpr(val, power=0.5, h=hb, gate_lo_pct=g):.4f}  "
              f"train={tpr(tr, power=0.5, h=hb, gate_lo_pct=g):.4f}")

    print(f"\ntotal {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
