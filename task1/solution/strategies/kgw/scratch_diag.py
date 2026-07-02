"""Scratch: diagnose the 0.1%FPR bottleneck; test dedup + multi-scale window combos."""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1]))
from common import data, metric
from kgw_detector import GAMMA, CONTEXT_WIDTH
from scratch_tune import green_bits_for_split, windowed_z
from kgw_detector import GreenListEngine

eng = GreenListEngine()
tr_rows, tr_g = green_bits_for_split("train", eng)
va_rows, va_g = green_bits_for_split("validation", eng)


def dedup_keep(token_ids):
    """within-doc: keep[i]=True if the 4-gram ending at i is its first occurrence."""
    n = len(token_ids); keep = np.zeros(n, bool)
    seen = set()
    for i in range(CONTEXT_WIDTH - 1, n):
        ng = tuple(token_ids[i - CONTEXT_WIDTH + 1:i + 1])
        if ng not in seen:
            seen.add(ng); keep[i] = True
    return keep


def windowed_z_masked(g, keep, half, gamma=GAMMA):
    """centered window z over green bits, counting only positions where keep=True."""
    n = len(g)
    m = keep.astype(np.float64)
    gs = g.astype(np.float64) * m
    cs_g = np.concatenate([[0.0], np.cumsum(gs)])
    cs_m = np.concatenate([[0.0], np.cumsum(m)])
    idx = np.arange(n)
    a = np.clip(idx - half, 0, n); b = np.clip(idx + half + 1, 0, n)
    green = cs_g[b] - cs_g[a]; cnt = cs_m[b] - cs_m[a]
    denom = np.sqrt(np.maximum(cnt, 1e-9) * gamma * (1 - gamma))
    z = (green - gamma * cnt) / denom
    z[cnt < 1] = 0.0
    return z


def roc(rows, score_fn, fprs=(0.0005, 0.001, 0.002, 0.005, 0.01, 0.05)):
    S, Y = [], []
    for r in rows:
        S.append(score_fn(r)); Y.append(np.asarray(r["labels"]))
    s = np.concatenate(S); y = np.concatenate(Y)
    return {f: metric.tpr_at_fpr(s, y, f) for f in fprs}


gmap = {r["document_id"]: g for r, g in zip(va_rows, va_g)}
keepmap = {r["document_id"]: dedup_keep(r["token_ids"]) for r in va_rows}


def sf_plain(half):
    return lambda r: windowed_z(gmap[r["document_id"]], half)


def sf_dedup(half):
    return lambda r: windowed_z_masked(gmap[r["document_id"]], keepmap[r["document_id"]], half)


def sf_min(h1, h2):
    def f(r):
        g = gmap[r["document_id"]]
        return np.minimum(windowed_z(g, h1), windowed_z(g, h2))
    return f


def sf_dedup_min(h1, h2):
    def f(r):
        g = gmap[r["document_id"]]; k = keepmap[r["document_id"]]
        return np.minimum(windowed_z_masked(g, k, h1), windowed_z_masked(g, k, h2))
    return f


print("=== ROC profile: plain windowed z (validation) ===")
for half in (2, 3, 5, 10, 20):
    r = roc(va_rows, sf_plain(half))
    print(f"  half={half:3d}: " + "  ".join(f"{int(f*10000)/100}%={r[f]:.4f}" for f in r))

print("\n=== dedup (ignore_repeated_ngrams) windowed z ===")
for half in (2, 3, 5, 10, 20, 40):
    r = roc(va_rows, sf_dedup(half))
    print(f"  half={half:3d}: TPR@0.1%={r[0.001]:.4f}  @0.05%={r[0.0005]:.4f}  @1%={r[0.01]:.4f}")

print("\n=== min(z_small, z_large) plain ===")
for h1, h2 in [(3, 20), (5, 30), (5, 50), (10, 50), (3, 40)]:
    r = roc(va_rows, sf_min(h1, h2))
    print(f"  min(h{h1},h{h2}): TPR@0.1%={r[0.001]:.4f}  @0.05%={r[0.0005]:.4f}")

print("\n=== dedup + min(z_small, z_large) ===")
for h1, h2 in [(3, 20), (5, 30), (5, 50), (10, 50)]:
    r = roc(va_rows, sf_dedup_min(h1, h2))
    print(f"  dedup min(h{h1},h{h2}): TPR@0.1%={r[0.001]:.4f}  @0.05%={r[0.0005]:.4f}")
