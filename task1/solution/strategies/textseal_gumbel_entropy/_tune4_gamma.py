#!/usr/bin/env python3
"""Test the doc's ACTUAL prescribed statistic for entropy-weighted detection:
an exact moment-matched Gamma p-value (textseal_for_dummies.md Sec 5.2, Eqs
5-6), not the Gaussian/CLT z-score our shipped detector uses.

wm_detect_entropy.weighted_gated_center_z computes
    z = (wmean - 1) * sqrt(n_eff / var),   n_eff = W1^2/W2
which is a NORMAL APPROXIMATION to the true null distribution of
S_combined = sum(w_i s_i). The doc's Eqs 5-6 say: moment-match to a Gamma
instead --
    theta_new = var * W2 / W1,   k_new = W1^2 / (var * W2) = W1 / theta_new
    p = P(S_combined > observed | H0) = Gamma(k_new, theta_new).sf(WS)
This matters most in exactly the regime our windows live in: small/sparse
windows (edges, heavy novelty-mask dedup) have SMALL n_eff / k_new, where a
Gamma(k,1) is meaningfully right-skewed and a Gaussian tail approximation
under/over-states significance -- i.e. this can change the RANKING (not just
the calibration) that TPR@0.1%FPR depends on.

We convert p -> an equivalent z via the standard-normal inverse survival
function (z_eq = Phi^-1(1-p)) so it stays poolable/gate-compatible with the
existing pipeline, but the TAIL PROBABILITY itself is now exact instead of a
CLT approximation.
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

BASELINE_VAL = 0.2722   # shared H=22, sqrt(H), 0.5B, Gaussian z


def gamma_gated_z(s: np.ndarray, mask: np.ndarray, fH: np.ndarray, var: float,
                   h: int, t0: float = 0.5, gate_w: float = 4.0) -> np.ndarray:
    """Same edge-gated centered-window structure as weighted_gated_center_z,
    but the CENTER window's significance is the exact moment-matched Gamma
    tail probability (Eqs 5-6) instead of a Gaussian z. Half-windows (used
    only for the edge gate, not for ranking) still use the cheap Gaussian z
    -- the gate is an engineering guard, not part of the doc's statistic."""
    n = s.shape[0]
    w = np.where(mask, fH, 0.0).astype(np.float64)
    w = np.maximum(w, 0.0)
    x = w * s
    w2 = w * w
    csx = np.concatenate([[0.0], np.cumsum(x)])
    csw = np.concatenate([[0.0], np.cumsum(w)])
    csq = np.concatenate([[0.0], np.cumsum(w2)])
    idx = np.arange(n)

    def _sums(lo, hi):
        W1 = csw[hi] - csw[lo]
        W2 = csq[hi] - csq[lo]
        WS = csx[hi] - csx[lo]
        return W1, W2, WS

    def _z_gauss(lo, hi):
        W1, W2, WS = _sums(lo, hi)
        wmean = np.where(W1 > 0, WS / np.maximum(W1, 1e-12), 1.0)
        n_eff = np.where(W2 > 0, (W1 * W1) / np.maximum(W2, 1e-12), 0.0)
        return (wmean - 1.0) * np.sqrt(np.maximum(n_eff, 0.0) / var)

    # centered window: EXACT gamma p-value -> equivalent z
    lo = np.maximum(0, idx - h)
    hi = np.minimum(n, idx + h + 1)
    W1, W2, WS = _sums(lo, hi)
    valid = W1 > 1e-9
    theta_new = np.where(valid, var * np.maximum(W2, 1e-12) / np.maximum(W1, 1e-12), 1.0)
    k_new = np.where(valid, W1 / np.maximum(theta_new, 1e-12), 1e-6)
    k_new = np.maximum(k_new, 1e-6)
    theta_new = np.maximum(theta_new, 1e-12)
    p = stats.gamma.sf(WS, a=k_new, scale=theta_new)
    p = np.clip(p, 1e-300, 1.0)
    z_center = stats.norm.isf(p)
    z_center = np.where(valid, z_center, 0.0)

    # half-windows: cheap Gaussian z, only for the edge gate
    l0 = np.maximum(0, idx - h + 1)
    zl = _z_gauss(l0, idx + 1)
    r1 = np.minimum(n, idx + h)
    zr = _z_gauss(idx, r1)
    gate = np.clip((np.minimum(zl, zr) - t0) / gate_w, 0.0, 1.0)
    return z_center * gate


def z_docs(docs, hg, ht, power=0.5, gamma=True):
    Zs, Ys = [], []
    for d in docs:
        fH = np.power(np.maximum(d["H"], 0.0), power)
        fn = gamma_gated_z if gamma else we.weighted_gated_center_z
        zg = fn(d["sg"], d["mg"], fH, we.THETA_GUMBEL, hg)
        zt = fn(d["st"], d["mt"], fH, we.THETA_TEXTSEAL, ht)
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

    base_gauss = tpr(val, hg=22, ht=22, gamma=False)
    print(f"[regression] Gaussian z, shared H=22 -> val={base_gauss:.4f} (target {BASELINE_VAL})")
    base_gamma = tpr(val, hg=22, ht=22, gamma=True)
    print(f"[compare]    exact Gamma, shared H=22 -> val={base_gamma:.4f}\n")

    print("=== H sweep: Gaussian z vs exact Gamma (shared H both channels) ===")
    grid = [12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 34, 38, 44]
    best_g, best_z = (-1, None), (-1, None)
    for h in grid:
        vz = tpr(val, hg=h, ht=h, gamma=False)
        vg = tpr(val, hg=h, ht=h, gamma=True)
        tz = tpr(tr, hg=h, ht=h, gamma=False)
        tg = tpr(tr, hg=h, ht=h, gamma=True)
        if vz > best_z[0]:
            best_z = (vz, h)
        if vg > best_g[0]:
            best_g = (vg, h)
        print(f"  H={h:2d}: gauss val={vz:.4f} train={tz:.4f}  |  gamma val={vg:.4f} train={tg:.4f}")

    print(f"\nbest Gaussian: H={best_z[1]} val={best_z[0]:.4f}")
    print(f"best Gamma:    H={best_g[1]} val={best_g[0]:.4f}")
    print(f"delta (gamma-gauss best): {best_g[0]-best_z[0]:+.4f}")
    print(f"\ntotal {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
