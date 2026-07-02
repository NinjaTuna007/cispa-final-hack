"""Scratch: finalize multi-scale config (robust across train/val/pooled)."""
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


def evals(scorer, fpr=0.001):
    def one(rows, gs, keeps):
        S, Y = [], []
        for r, g, k in zip(rows, gs, keeps):
            S.append(scorer(g, k, r)); Y.append(np.asarray(r["labels"]))
        return np.concatenate(S), np.concatenate(Y)
    st, yt = one(tr_rows, tr_g, tr_keep); sv, yv = one(va_rows, va_g, va_keep)
    return (metric.tpr_at_fpr(st, yt, fpr), metric.tpr_at_fpr(sv, yv, fpr),
            metric.tpr_at_fpr(np.concatenate([st, sv]), np.concatenate([yt, yv]), fpr))


def multiscale_mean(halves):
    return lambda g, k, r: np.mean([wz(g, k, h) for h in halves], axis=0)


print("=== multi-scale mean, denser scale sets ===")
sets = [[15, 25, 40], [15, 20, 25, 30, 40], [12, 18, 25, 35, 50],
        [15, 22, 30, 45], [10, 18, 28, 42, 60], [15, 25, 40, 60]]
results = []
for c in sets:
    t, v, p = evals(multiscale_mean(c))
    results.append((c, t, v, p))
    print(f"  {str(c):26s}: train={t:.4f}  val={v:.4f}  pooled={p:.4f}  min(t,v)={min(t,v):.4f}")

print("\n=== multi-scale mean + own-bit boost alpha ===")
for c in ([15, 25, 40], [12, 18, 25, 35, 50]):
    for al in (0.0, 0.2, 0.4):
        f = lambda g, k, r, cc=c, a=al: np.mean([wz(g, k, h) for h in cc], axis=0) + a * g.astype(float)
        t, v, p = evals(f)
        print(f"  {str(c):22s} alpha={al}: train={t:.4f}  val={v:.4f}  pooled={p:.4f}")

# stability check at nearby FPRs for the chosen config
print("\n=== chosen config stability across FPR (mean[12,18,25,35,50]) ===")
chosen = multiscale_mean([12, 18, 25, 35, 50])
for fpr in (0.0005, 0.001, 0.002, 0.005):
    t, v, p = evals(chosen, fpr)
    print(f"  FPR={fpr*100:.2f}%: train={t:.4f}  val={v:.4f}  pooled={p:.4f}")
