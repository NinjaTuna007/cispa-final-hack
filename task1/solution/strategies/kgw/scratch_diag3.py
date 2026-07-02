"""Scratch: inspect top clean false-positives; test left/right-min window (anti boundary-bleed)."""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1]))
from common import data, metric
from kgw_detector import GAMMA, CONTEXT_WIDTH, GreenListEngine
from scratch_tune import green_bits_for_split
from scratch_diag2 import dedup_keep, wz

eng = GreenListEngine()
tr_rows, tr_g = green_bits_for_split("train", eng)
va_rows, va_g = green_bits_for_split("validation", eng)
tr_keep = [dedup_keep(r["token_ids"]) for r in tr_rows]
va_keep = [dedup_keep(r["token_ids"]) for r in va_rows]


def cs(x):
    return np.concatenate([[0.0], np.cumsum(x)])


def side_z(g, keep, half, gamma=GAMMA):
    """Return (left_z, right_z): windows [i-half,i] and [i,i+half], dedup-counted."""
    n = len(g); m = keep.astype(np.float64); gs = g.astype(np.float64) * m
    csg = cs(gs); csm = cs(m); idx = np.arange(n)

    def zc(a, b):
        a = np.clip(a, 0, n); b = np.clip(b, 0, n)
        green = csg[b] - csg[a]; cnt = csm[b] - csm[a]
        z = (green - gamma * cnt) / np.sqrt(np.maximum(cnt, 1e-9) * gamma * (1 - gamma))
        z[cnt < 1] = 0.0
        return z
    left = zc(idx - half, idx + 1)
    right = zc(idx, idx + half + 1)
    return left, right


def eval_scorer(rows, gs, keeps, scorer, fpr=0.001):
    S, Y = [], []
    for r, g, k in zip(rows, gs, keeps):
        S.append(scorer(g, k, r)); Y.append(np.asarray(r["labels"]))
    return metric.tpr_at_fpr(np.concatenate(S), np.concatenate(Y), fpr)


# ---- inspect top clean FPs for dedup half=22 ----
print("=== top clean false-positives (val, dedup half=22) ===")
allS, allY, meta = [], [], []
for r, g, k in zip(va_rows, va_g, va_keep):
    z = wz(g, k, 22); lab = np.asarray(r["labels"])
    allS.append(z); allY.append(lab)
    for i in range(len(z)):
        meta.append((r["document_id"], i, len(lab)))
S = np.concatenate(allS); Y = np.concatenate(allY)
# distance of each clean token to nearest watermarked token, per doc
dist = []
for r in va_rows:
    lab = np.asarray(r["labels"]); pos = np.where(lab == 1)[0]
    n = len(lab); d = np.full(n, 10**6)
    if len(pos):
        allidx = np.arange(n)
        d = np.min(np.abs(allidx[:, None] - pos[None, :]), axis=1)
    dist.append(d)
D = np.concatenate(dist)
clean = Y == 0
order = np.argsort(-S)
topclean = [i for i in order if clean[i]][:40]
d_top = D[topclean]
print(f"  of top-40 clean-scoring tokens: dist-to-nearest-WM: "
      f"<=3:{(d_top<=3).sum()}  <=10:{(d_top<=10).sum()}  <=25:{(d_top<=25).sum()}  >25:{(d_top>25).sum()}")
print(f"  (if many are <=25, boundary-bleed dominates the FPR threshold)")

# ---- left/right min window sweep ----
print("\n=== min(left_z, right_z) dedup (train | val) ===")
for half in (12, 15, 20, 25, 30, 40, 50):
    def sc(g, k, r, h=half):
        l, rr = side_z(g, k, h); return np.minimum(l, rr)
    t = eval_scorer(tr_rows, tr_g, tr_keep, sc); v = eval_scorer(va_rows, va_g, va_keep, sc)
    print(f"  half={half:3d}: train={t:.4f}  val={v:.4f}  mean={(t+v)/2:.4f}")

print("\n=== min(left,right) WITHOUT dedup ===")
allkeep_tr = [np.ones(len(r['token_ids']), bool) for r in tr_rows]
allkeep_va = [np.ones(len(r['token_ids']), bool) for r in va_rows]
# but keep first-3 unscored out: side_z uses g which is 0 there and counts them -> emulate by masking first 3
for lst, rows in ((allkeep_tr, tr_rows), (allkeep_va, va_rows)):
    for kk in lst:
        kk[:CONTEXT_WIDTH - 1] = False
for half in (15, 25, 40):
    def sc(g, k, r, h=half):
        l, rr = side_z(g, k, h); return np.minimum(l, rr)
    t = eval_scorer(tr_rows, tr_g, allkeep_tr, sc); v = eval_scorer(va_rows, va_g, allkeep_va, sc)
    print(f"  half={half:3d}: train={t:.4f}  val={v:.4f}")

print("\n=== harmonic-ish: min(left,right) + 0.15*centered  (dedup) ===")
from scratch_diag2 import wz as wzc
for half in (20, 25, 30):
    def sc(g, k, r, h=half):
        l, rr = side_z(g, k, h); return np.minimum(l, rr) + 0.15 * wzc(g, k, h)
    t = eval_scorer(tr_rows, tr_g, tr_keep, sc); v = eval_scorer(va_rows, va_g, va_keep, sc)
    print(f"  half={half:3d}: train={t:.4f}  val={v:.4f}")
