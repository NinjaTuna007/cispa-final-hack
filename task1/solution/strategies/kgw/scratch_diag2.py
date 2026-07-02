"""Scratch: refine dedup detector; tune on train+val jointly; test gating/boost."""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1]))
from common import data, metric
from kgw_detector import GAMMA, CONTEXT_WIDTH, GreenListEngine
from scratch_tune import green_bits_for_split

eng = GreenListEngine()
tr_rows, tr_g = green_bits_for_split("train", eng)
va_rows, va_g = green_bits_for_split("validation", eng)


def dedup_keep(token_ids, first_scored=CONTEXT_WIDTH - 1):
    n = len(token_ids); keep = np.zeros(n, bool); seen = set()
    for i in range(first_scored, n):
        ng = tuple(token_ids[i - CONTEXT_WIDTH + 1:i + 1])
        if ng not in seen:
            seen.add(ng); keep[i] = True
    return keep


def wz(g, keep, half, gamma=GAMMA):
    n = len(g); m = keep.astype(np.float64)
    gs = g.astype(np.float64) * m
    cs_g = np.concatenate([[0.0], np.cumsum(gs)]); cs_m = np.concatenate([[0.0], np.cumsum(m)])
    idx = np.arange(n); a = np.clip(idx - half, 0, n); b = np.clip(idx + half + 1, 0, n)
    green = cs_g[b] - cs_g[a]; cnt = cs_m[b] - cs_m[a]
    z = (green - gamma * cnt) / np.sqrt(np.maximum(cnt, 1e-9) * gamma * (1 - gamma))
    z[cnt < 1] = 0.0
    return z


# precompute keep masks
tr_keep = [dedup_keep(r["token_ids"]) for r in tr_rows]
va_keep = [dedup_keep(r["token_ids"]) for r in va_rows]


def eval_split(rows, gs, keeps, scorer, fpr=0.001):
    S, Y = [], []
    for r, g, k in zip(rows, gs, keeps):
        S.append(scorer(g, k, r)); Y.append(np.asarray(r["labels"]))
    return metric.tpr_at_fpr(np.concatenate(S), np.concatenate(Y), fpr)


print("=== dedup within-doc, fine half sweep (train | val) ===")
for half in (12, 15, 18, 20, 22, 25, 28, 30, 35, 45):
    sc = lambda g, k, r, h=half: wz(g, k, h)
    t = eval_split(tr_rows, tr_g, tr_keep, sc)
    v = eval_split(va_rows, va_g, va_keep, sc)
    print(f"  half={half:3d}: train={t:.4f}  val={v:.4f}  mean={(t+v)/2:.4f}")

print("\n=== own-bit boost: z + alpha*g  (half=20, val) ===")
for alpha in (0.0, 0.25, 0.5, 1.0, 2.0):
    sc = lambda g, k, r, al=alpha: wz(g, k, 20) + al * g.astype(float)
    t = eval_split(tr_rows, tr_g, tr_keep, sc); v = eval_split(va_rows, va_g, va_keep, sc)
    print(f"  alpha={alpha}: train={t:.4f}  val={v:.4f}")

print("\n=== gate: zero score where own token is red (half=20) ===")
for gate in (0.0, 0.3, 0.5, 1.0):
    # score = z * (gate + (1-gate)*g)  -> gate=1 no gating, gate=0 hard gate
    sc = lambda g, k, r, ga=gate: wz(g, k, 20) * (ga + (1 - ga) * g.astype(float))
    t = eval_split(tr_rows, tr_g, tr_keep, sc); v = eval_split(va_rows, va_g, va_keep, sc)
    print(f"  gate={gate}: train={t:.4f}  val={v:.4f}")

print("\n=== combine train+val pooled (half sweep, single pooled metric) ===")
for half in (15, 18, 20, 22, 25, 30):
    S, Y = [], []
    for rows, gs, keeps in ((tr_rows, tr_g, tr_keep), (va_rows, va_g, va_keep)):
        for r, g, k in zip(rows, gs, keeps):
            S.append(wz(g, k, half)); Y.append(np.asarray(r["labels"]))
    tpr = metric.tpr_at_fpr(np.concatenate(S), np.concatenate(Y), 0.001)
    print(f"  half={half:3d}: pooled(train+val) TPR@0.1%={tpr:.4f}")
