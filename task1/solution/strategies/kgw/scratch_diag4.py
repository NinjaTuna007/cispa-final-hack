"""Scratch: Gaussian-weighted window + multi-scale ensembles; finalize robust config."""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1]))
from common import metric
from kgw_detector import GAMMA, CONTEXT_WIDTH, GreenListEngine
from scratch_tune import green_bits_for_split
from scratch_diag2 import dedup_keep, wz

eng = GreenListEngine()
tr_rows, tr_g = green_bits_for_split("train", eng)
va_rows, va_g = green_bits_for_split("validation", eng)
tr_keep = [dedup_keep(r["token_ids"]) for r in tr_rows]
va_keep = [dedup_keep(r["token_ids"]) for r in va_rows]


def gauss_z(g, keep, sigma, trunc=3.0, gamma=GAMMA):
    """Gaussian-weighted centered green-fraction z (dedup-counted)."""
    n = len(g); m = keep.astype(np.float64); gs = g.astype(np.float64) * m
    half = int(trunc * sigma)
    x = np.arange(-half, half + 1)
    w = np.exp(-0.5 * (x / sigma) ** 2)
    green = np.convolve(gs, w, mode="same")
    cnt = np.convolve(m, w, mode="same")
    # effective sample size for weighted z: sum(w)^2 / sum(w^2) scaling -> use cnt with var gamma(1-gamma)
    denom = np.sqrt(np.maximum(cnt, 1e-9) * gamma * (1 - gamma))
    z = (green - gamma * cnt) / denom
    z[cnt < 1] = 0.0
    return z


def evals(scorer, fpr=0.001):
    def one(rows, gs, keeps):
        S, Y = [], []
        for r, g, k in zip(rows, gs, keeps):
            S.append(scorer(g, k, r)); Y.append(np.asarray(r["labels"]))
        return np.concatenate(S), np.concatenate(Y)
    st, yt = one(tr_rows, tr_g, tr_keep); sv, yv = one(va_rows, va_g, va_keep)
    t = metric.tpr_at_fpr(st, yt, fpr); v = metric.tpr_at_fpr(sv, yv, fpr)
    p = metric.tpr_at_fpr(np.concatenate([st, sv]), np.concatenate([yt, yv]), fpr)
    return t, v, p


print("=== Gaussian-weighted centered dedup z ===")
for sig in (8, 10, 12, 15, 20, 25):
    t, v, p = evals(lambda g, k, r, s=sig: gauss_z(g, k, s))
    print(f"  sigma={sig:3d}: train={t:.4f}  val={v:.4f}  pooled={p:.4f}")

print("\n=== mean of boxcar z over halves {15,22,30} ===")
for combo in ([15, 22, 30], [18, 25, 35], [15, 25, 40], [20, 30]):
    t, v, p = evals(lambda g, k, r, c=combo: np.mean([wz(g, k, h) for h in c], axis=0))
    print(f"  mean{combo}: train={t:.4f}  val={v:.4f}  pooled={p:.4f}")

print("\n=== max of boxcar z over halves ===")
for combo in ([15, 22, 30], [15, 25, 40]):
    t, v, p = evals(lambda g, k, r, c=combo: np.max([wz(g, k, h) for h in c], axis=0))
    print(f"  max{combo}: train={t:.4f}  val={v:.4f}  pooled={p:.4f}")

print("\n=== single boxcar dedup baselines (ref) ===")
for h in (20, 22, 25):
    t, v, p = evals(lambda g, k, r, hh=h: wz(g, k, hh))
    print(f"  half={h}: train={t:.4f}  val={v:.4f}  pooled={p:.4f}")
