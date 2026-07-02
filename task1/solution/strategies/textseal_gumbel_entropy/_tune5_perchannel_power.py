#!/usr/bin/env python3
"""Test decoupling the entropy-weighting EXPONENT per channel. The doc's
sqrt(H) finding (Sec 5.2, "why sqrt(H) and not H or H^1.5") was validated by
the paper specifically for TextSeal on a radioactivity task -- Gumbel-Max is a
different (single-key, theta_R=1 vs 0.5) mechanism and our _tune2.py only ever
swept ONE shared power for both channels. Sweep power_gumbel x power_textseal
independently at each channel's own H (still shared H=22, already confirmed
jointly optimal in _tune3)."""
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

BASELINE_VAL = 0.2722
H = 22


def z_docs(docs, pg, pt, h=H):
    Zs, Ys = [], []
    for d in docs:
        fHg = np.power(np.maximum(d["H"], 0.0), pg)
        fHt = np.power(np.maximum(d["H"], 0.0), pt)
        zg = we.weighted_gated_center_z(d["sg"], d["mg"], fHg, we.THETA_GUMBEL, h)
        zt = we.weighted_gated_center_z(d["st"], d["mt"], fHt, we.THETA_TEXTSEAL, h)
        Zs.append(np.maximum(zg, zt))
        Ys.append(d["y"])
    return np.concatenate(Zs), np.concatenate(Ys)


def tpr(docs, **kw):
    z, y = z_docs(docs, **kw)
    return metric.tpr_at_fpr(z, y, 0.001)


def main():
    t0 = time.time()
    val, _ = precompute("validation")
    tr, _ = precompute("train")
    print(f"precomputed val+train in {time.time()-t0:.1f}s\n")

    base = tpr(val, pg=0.5, pt=0.5)
    print(f"[regression] pg=pt=0.5, H={H} -> val={base:.4f} (target {BASELINE_VAL})\n")

    powers = [0.0, 0.25, 0.33, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.5, 2.0]
    print(f"=== 2D sweep power_gumbel x power_textseal over {powers} (val TPR) ===")
    best = (base, 0.5, 0.5)
    for pg in powers:
        row = []
        for pt in powers:
            v = tpr(val, pg=pg, pt=pt)
            row.append(v)
            if v > best[0]:
                best = (v, pg, pt)
        print(f"  pg={pg:<4}: " + " ".join(f"{x:.3f}" for x in row))

    print(f"\nbest: val={best[0]:.4f} at pg={best[1]}, pt={best[2]} (shared baseline {BASELINE_VAL})")

    if best[0] > BASELINE_VAL + 1e-9:
        v, pg, pt = best
        t = tpr(tr, pg=pg, pt=pt)
        zc = np.concatenate([z_docs(val, pg, pt)[0], z_docs(tr, pg, pt)[0]])
        yc = np.concatenate([z_docs(val, pg, pt)[1], z_docs(tr, pg, pt)[1]])
        p = metric.tpr_at_fpr(zc, yc, 0.001)
        print(f"  cross-check: train={t:.4f} pooled={p:.4f}")

    print(f"\ntotal {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
