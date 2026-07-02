#!/usr/bin/env python3
"""§6.3 greedy geometric-cover extraction (the core §6 mechanism), evaluated on
our per-token pooled TPR@0.1%FPR metric -- plus a diagnostic of WHERE the
shipped single-scale detector's misses actually are, to explain the multi-scale
result from _tune6.

§6.3 as implemented: dyadic window LENGTHS L in {L0,2L0,...}, stride L/2 (§6.2
geometric cover); each window scored by its entropy-weighted z (Kish n_eff,
~N(0,1) null); greedily accept the most significant window, mask its tokens,
repeat up to Y_max disjoint zones; a token's score = z of the accepted window
covering it (0 elsewhere). This is a HARD localization (segmentation) rather
than the smooth per-token sliding statistic we ship.

The miss diagnostic answers: at the shipped H=22 operating point, are the missed
watermarked tokens in long-run INTERIORS (where §6's bigger windows would help)
or at run BOUNDARIES / short / low-entropy runs (where they would NOT)?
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

BASELINE_VAL = 0.2722


# --------------------------------------------------------------------------- #
#  §6.3 greedy extraction
# --------------------------------------------------------------------------- #
def _weighted_window_z(s, w, var, lo, hi):
    """Entropy-weighted z of a single window [lo,hi) (Kish n_eff)."""
    ws = np.sum(w[lo:hi] * s[lo:hi])
    w1 = np.sum(w[lo:hi])
    w2 = np.sum(w[lo:hi] * w[lo:hi])
    if w1 <= 0 or w2 <= 0:
        return 0.0
    wmean = ws / w1
    n_eff = (w1 * w1) / w2
    return (wmean - 1.0) * np.sqrt(n_eff / var)


def _dyadic_windows(n, l_min=32, stride_frac=0.5):
    """(lo,hi) windows: lengths L0,2L0,... (L0=smallest pow2>=l_min), stride L/2."""
    if n < l_min:
        return [(0, n)]
    wins = []
    L = 1 << int(np.ceil(np.log2(l_min)))
    while L <= n:
        stride = max(1, int(L * stride_frac))
        start = 0
        while start < n:
            wins.append((start, min(start + L, n)))
            if start + L >= n:
                break
            start += stride
        L *= 2
    wins.append((0, n))   # global window (§6.4 global branch)
    return wins


def greedy_channel(s, mask, fH, var, l_min=32, y_max=5, floor=0.0):
    """Per-token z from greedy disjoint-window extraction on one channel."""
    n = len(s)
    w = np.where(mask, np.maximum(fH, 0.0), 0.0)
    out = np.zeros(n)
    wins = _dyadic_windows(n, l_min)
    # score every candidate once
    scored = [( _weighted_window_z(s, w, var, lo, hi), lo, hi) for (lo, hi) in wins]
    scored.sort(key=lambda x: -x[0])
    taken = np.zeros(n, dtype=bool)
    accepted = 0
    for z, lo, hi in scored:
        if accepted >= y_max or z <= floor:
            break
        if taken[lo:hi].any():
            continue                      # disjoint (greedy mask, §6.3)
        out[lo:hi] = z
        taken[lo:hi] = True
        accepted += 1
    return out


def greedy_doc(d, power=0.5, l_min=32, y_max=5):
    fH = np.power(np.maximum(d["H"], 0.0), power)
    zg = greedy_channel(d["sg"], d["mg"], fH, we.THETA_GUMBEL, l_min, y_max)
    zt = greedy_channel(d["st"], d["mt"], fH, we.THETA_TEXTSEAL, l_min, y_max)
    return np.maximum(zg, zt)


def eval_greedy(docs, **kw):
    Zs, Ys = [], []
    for d in docs:
        Zs.append(greedy_doc(d, **kw))
        Ys.append(d["y"])
    return metric.tpr_at_fpr(np.concatenate(Zs), np.concatenate(Ys), 0.001)


# --------------------------------------------------------------------------- #
#  miss diagnostic for the shipped single-scale H=22 detector
# --------------------------------------------------------------------------- #
def shipped_z(d, h=22, power=0.5):
    fH = np.power(np.maximum(d["H"], 0.0), power)
    zg = we.weighted_gated_center_z(d["sg"], d["mg"], fH, we.THETA_GUMBEL, h)
    zt = we.weighted_gated_center_z(d["st"], d["mt"], fH, we.THETA_TEXTSEAL, h)
    return np.maximum(zg, zt)


def dist_to_boundary(y):
    """For each token, distance to nearest 0/1 transition (0 = on a boundary)."""
    y = np.asarray(y, dtype=int)
    n = len(y)
    change = np.flatnonzero(np.diff(y) != 0)
    if len(change) == 0:
        return np.full(n, n)
    bpos = np.concatenate([change, change + 1])
    idx = np.arange(n)
    return np.min(np.abs(idx[:, None] - bpos[None, :]), axis=1)


def miss_diag(docs, thr_fpr=0.001):
    # pooled threshold at 0.1% FPR
    Z = np.concatenate([shipped_z(d) for d in docs])
    Y = np.concatenate([d["y"] for d in docs]).astype(int)
    null = Z[Y == 0]
    thr = np.quantile(null, 1 - thr_fpr)
    # per-token features on watermarked tokens
    Hall = np.concatenate([d["H"] for d in docs])
    Ball = np.concatenate([dist_to_boundary(d["y"]) for d in docs])
    wm = Y == 1
    detected = wm & (Z >= thr)
    missed = wm & (Z < thr)
    print(f"  0.1%FPR threshold z={thr:.3f}; wm tokens={wm.sum()}, "
          f"detected={detected.sum()} ({detected.sum()/wm.sum():.1%}), "
          f"missed={missed.sum()}")
    for name, m in (("detected", detected), ("missed", missed)):
        print(f"    {name:9s}: median dist-to-boundary={np.median(Ball[m]):.0f}  "
              f"median H={np.median(Hall[m]):.2f}  "
              f"frac within 10tok of boundary={np.mean(Ball[m] <= 10):.1%}")


def main():
    t0 = time.time()
    val, _ = precompute("validation")
    tr, _ = precompute("train")
    print(f"precomputed val+train in {time.time()-t0:.1f}s\n")

    print(f"[baseline] shipped single-scale H=22: val={BASELINE_VAL}\n")

    print("=== §6.3 greedy dyadic extraction (val | train) ===")
    for l_min in (32, 48, 64):
        for y_max in (3, 5, 8):
            v = eval_greedy(val, l_min=l_min, y_max=y_max)
            t = eval_greedy(tr, l_min=l_min, y_max=y_max)
            print(f"  L_min={l_min:2d} Y_max={y_max}: val={v:.4f} train={t:.4f}")

    print("\n=== miss diagnostic: WHERE does shipped H=22 lose watermarked tokens? ===")
    print("  (if misses are at boundaries/low-H, bigger §6 windows can't help;")
    print("   if misses are in long-run interiors, they could)")
    miss_diag(val + tr)

    print(f"\ntotal {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
