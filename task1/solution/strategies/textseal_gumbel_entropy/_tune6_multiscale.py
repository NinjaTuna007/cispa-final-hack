#!/usr/bin/env python3
"""Faithful implementation + evaluation of textseal_for_dummies.md Section 6
(localized detection), specialized to our PER-TOKEN pooled TPR@0.1%FPR metric.

WHY (premise confirmed by _diag_spans.py): watermarked runs span [24,320] tok
(~5 octaves); 78% of watermarked tokens live in runs LONGER than 2 windows, so
the shipped single fixed-scale detector (half-width H=22, a 45-tok window) is
UNDERPOWERED on the bulk of the signal. Under H1 a window sitting inside a
sustained span has E[z]=(mu-1)*sqrt(n_eff/var) -- it GROWS with window size --
so a run-matched larger window yields a much higher z than the fixed 45-tok one.

WHAT §6 prescribes and how it maps to per-token scoring:
 - §6.2 dyadic cover: test window lengths L in {L0, 2L0, 4L0, ...}. Here we
   evaluate an entropy-weighted gated-center z at a GEOMETRIC set of half-widths
   h and take, per token, the best evidence across scales -- the effective
   window adapts to the local run length (the whole point of §6).
 - per-scale HALO GATING: reuse we.weighted_gated_center_z, whose edge gate
   (min of the two half-window z's) zeroes null tokens whose large centered
   window bleeds into a neighbouring span. Essential at large scales, where the
   halo is widest. This is §6's "don't let the window boundary leak" made
   per-token.
 - §6.4 multiple-testing: a max over K scales of ~N(0,1) nulls is inflated
   (~sqrt(2 ln K)); pure-null tokens inflate together (rank-preserving) but
   halo tokens can inflate more at coarse scales. Two combine rules tested:
     (a) plain  : Z = max_s z_s
     (b) bonf   : per scale convert z->corrected significance using that
                  scale's window count M_s ~ n/h_s (finer scale = more windows
                  = larger tax), then max. Down-weights noisy fine-scale spikes.
 - family max (gumbel vs textseal) is kept, orthogonal to scale.

Reports val | train | pooled TPR@0.1%FPR (per the 7B lesson: a val-only <0.02
gain is noise; require train + pooled to move too).
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
SOLUTION_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, SOLUTION_DIR)

import wm_detect_entropy as we               # noqa: E402
from common import metric                    # noqa: E402
from _tune import precompute                 # noqa: E402

BASELINE_VAL = 0.2722       # shipped: single scale h=22, sqrt(H), 0.5B
BASELINE_TRAIN = 0.1939
BASELINE_POOLED = 0.2249


def _z_at_scale(d, h, power=0.5, t0=0.5):
    """Family-combined (max gumbel/textseal) entropy-weighted gated-center z
    at a single window half-width h, per token."""
    fH = np.power(np.maximum(d["H"], 0.0), power)
    zg = we.weighted_gated_center_z(d["sg"], d["mg"], fH, we.THETA_GUMBEL, h, t0)
    zt = we.weighted_gated_center_z(d["st"], d["mt"], fH, we.THETA_TEXTSEAL, h, t0)
    return np.maximum(zg, zt)


def multiscale_z(d, scales, power=0.5, t0=0.5, combine="max"):
    """Per-token statistic combining several window half-widths (§6 dyadic
    cover). combine='max' = best evidence across scales; combine='bonf' =
    Bonferroni-tax each scale by its window count M_s ~ n/h before maxing."""
    n = len(d["sg"])
    Zs = [_z_at_scale(d, h, power, t0) for h in scales]
    if combine == "max":
        return np.maximum.reduce(Zs)
    if combine == "bonf":
        best = np.full(n, -np.inf)
        for h, z in zip(scales, Zs):
            M_s = max(n / max(h, 1), 1.0)          # independent windows at scale
            p = stats.norm.sf(z)                    # one-sided raw p
            p_corr = np.clip(M_s * p, 1e-300, 1.0)  # union-bound tax (§6.4)
            z_corr = stats.norm.isf(p_corr)
            best = np.maximum(best, z_corr)
        return best
    raise ValueError(combine)


def score_split(docs, scales, **kw):
    Zs, Ys = [], []
    for d in docs:
        Zs.append(multiscale_z(d, scales, **kw))
        Ys.append(d["y"])
    return np.concatenate(Zs), np.concatenate(Ys)


def tpr(docs, scales, **kw):
    z, y = score_split(docs, scales, **kw)
    return metric.tpr_at_fpr(z, y, 0.001)


def triple(val, tr, scales, **kw):
    v = tpr(val, scales, **kw)
    t = tpr(tr, scales, **kw)
    zc = np.concatenate([score_split(val, scales, **kw)[0], score_split(tr, scales, **kw)[0]])
    yc = np.concatenate([score_split(val, scales, **kw)[1], score_split(tr, scales, **kw)[1]])
    p = metric.tpr_at_fpr(zc, yc, 0.001)
    return v, t, p


def main():
    t0 = time.time()
    val, _ = precompute("validation")
    tr, _ = precompute("train")
    print(f"precomputed val+train in {time.time()-t0:.1f}s\n")

    # regression: single scale [22] must reproduce the shipped baseline
    v, t, p = triple(val, tr, [22])
    print(f"[regression] single-scale [22]: val={v:.4f} train={t:.4f} pooled={p:.4f}")
    print(f"             (target val={BASELINE_VAL} train={BASELINE_TRAIN} pooled={BASELINE_POOLED})\n")

    # candidate dyadic / geometric scale sets (half-widths), matched to runs [24,320]
    scale_sets = {
        "single[22]":            [22],
        "dyadic[16,32,64]":      [16, 32, 64],
        "dyadic[16,32,64,128]":  [16, 32, 64, 128],
        "dyadic[24,48,96,160]":  [24, 48, 96, 160],
        "dyadic[16,32,64,128,256]": [16, 32, 64, 128, 256],
        "geo[12,22,40,72,128]":  [12, 22, 40, 72, 128],
        "fine[12,16,24,32,48,64,96,128]": [12, 16, 24, 32, 48, 64, 96, 128],
        "coarse-only[64,128]":   [64, 128],
        "add-big[22,64,128]":    [22, 64, 128],
        "add-big[22,48,96,160]": [22, 48, 96, 160],
    }

    print("=== combine='max' (plain best-across-scales) ===")
    print(f"{'scale set':32s} {'val':>7} {'train':>7} {'pooled':>7}")
    best_max = (BASELINE_VAL, "single[22]")
    for name, scales in scale_sets.items():
        v, t, p = triple(val, tr, scales, combine="max")
        flag = "  <-- val+" if v > BASELINE_VAL else ""
        if p > BASELINE_POOLED and t > BASELINE_TRAIN and v > BASELINE_VAL:
            flag = "  <== ROBUST (all 3 up)"
        if v > best_max[0]:
            best_max = (v, name)
        print(f"{name:32s} {v:7.4f} {t:7.4f} {p:7.4f}{flag}")

    print("\n=== combine='bonf' (per-scale Bonferroni tax, §6.4) ===")
    print(f"{'scale set':32s} {'val':>7} {'train':>7} {'pooled':>7}")
    for name, scales in scale_sets.items():
        if len(scales) == 1:
            continue
        v, t, p = triple(val, tr, scales, combine="bonf")
        flag = "  <-- val+" if v > BASELINE_VAL else ""
        if p > BASELINE_POOLED and t > BASELINE_TRAIN and v > BASELINE_VAL:
            flag = "  <== ROBUST (all 3 up)"
        print(f"{name:32s} {v:7.4f} {t:7.4f} {p:7.4f}{flag}")

    print(f"\ntotal {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
