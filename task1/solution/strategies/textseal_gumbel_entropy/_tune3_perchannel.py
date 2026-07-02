#!/usr/bin/env python3
"""Per-channel window sweep -- testing the textseal_for_dummies.md insight that
TextSeal (dual-key early fusion, theta_R=0.5) and Gumbel-Max (single-key,
theta_R=1.0) have DIFFERENT null variances and therefore need not share one
window half-width H. `_tune.py`/`_tune2.py` only ever swept ONE shared H for
both channels (see wm_detect_entropy.EntropyWeightedDetector: `self.h` feeds
both weighted_gated_center_z(sg,...) and weighted_gated_center_z(st,...)).

This sweeps h_gumbel x h_textseal independently and reports val, train, and
pooled train+val TPR@0.1%FPR, to see if decoupling beats the shared-H optimum
(0.2722 @ H=22, 0.5B proxy) -- and to sanity-check any win isn't just val noise
(per RUNLOG: 90-doc val rides on ~40 clean tokens near the 0.1% FPR point).
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOLUTION_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, SOLUTION_DIR)

import wm_detect_entropy as we               # noqa: E402
from common import metric                    # noqa: E402
from _tune import precompute                 # noqa: E402

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
BASELINE_VAL = 0.2722   # shared H=22, sqrt(H), 0.5B


def z_docs_split(docs, hg, ht, power=0.5, t0=0.5):
    """Pooled (z, y) with INDEPENDENT window half-widths per channel."""
    Zs, Ys = [], []
    for d in docs:
        fH = np.power(np.maximum(d["H"], 0.0), power)
        zg = we.weighted_gated_center_z(d["sg"], d["mg"], fH, we.THETA_GUMBEL, hg, t0)
        zt = we.weighted_gated_center_z(d["st"], d["mt"], fH, we.THETA_TEXTSEAL, ht, t0)
        Zs.append(np.maximum(zg, zt))
        Ys.append(d["y"])
    return np.concatenate(Zs), np.concatenate(Ys)


def tpr_split(docs, **kw):
    z, y = z_docs_split(docs, **kw)
    return metric.tpr_at_fpr(z, y, 0.001)


def main():
    t0s = time.time()
    val, _ = precompute("validation")
    tr, _ = precompute("train")
    print(f"precomputed val+train in {time.time()-t0s:.1f}s\n")

    # sanity: shared H=22 must reproduce baseline
    base = tpr_split(val, hg=22, ht=22)
    print(f"[regression] shared H=22 -> val={base:.4f} (target {BASELINE_VAL})\n")

    grid = [14, 16, 18, 20, 22, 24, 26, 28, 30, 34, 38, 44, 54]
    print(f"=== 2D sweep h_gumbel x h_textseal over {grid} ===")
    print("(reporting val | train | pooled TPR@0.1%FPR; * = new best val)")

    best_val = (base, 22, 22)
    results = []
    for hg in grid:
        row = []
        for ht in grid:
            v = tpr_split(val, hg=hg, ht=ht)
            row.append(v)
            results.append((v, hg, ht))
            if v > best_val[0]:
                best_val = (v, hg, ht)
        print(f"  hg={hg:2d}: " + " ".join(f"{x:.3f}" for x in row))

    print(f"\nbest val: TPR={best_val[0]:.4f} at hg={best_val[1]}, ht={best_val[2]} "
          f"(shared-H baseline {BASELINE_VAL})")

    # cross-check top candidates on train + pooled to guard against val noise
    results.sort(key=lambda x: -x[0])
    print("\n=== top-8 candidates: val | train | pooled (train+val) ===")
    for v, hg, ht in results[:8]:
        t = tpr_split(tr, hg=hg, ht=ht)
        zc = np.concatenate([z_docs_split(val, hg=hg, ht=ht)[0], z_docs_split(tr, hg=hg, ht=ht)[0]])
        yc = np.concatenate([z_docs_split(val, hg=hg, ht=ht)[1], z_docs_split(tr, hg=hg, ht=ht)[1]])
        p = metric.tpr_at_fpr(zc, yc, 0.001)
        print(f"  hg={hg:2d} ht={ht:2d}: val={v:.4f} train={t:.4f} pooled={p:.4f}")

    # also report the shared-H diagonal for direct comparison
    print("\n=== shared-H diagonal (for reference) ===")
    for h in grid:
        v = tpr_split(val, hg=h, ht=h)
        t = tpr_split(tr, hg=h, ht=h)
        print(f"  H={h:2d}: val={v:.4f} train={t:.4f}")

    print(f"\ntotal {time.time()-t0s:.1f}s")


if __name__ == "__main__":
    main()
