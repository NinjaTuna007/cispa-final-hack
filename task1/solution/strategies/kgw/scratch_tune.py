"""Scratch: cache green bits, characterize KGW signal, sweep window sizes on validation."""
import sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))  # task1/solution

from common import data, metric
from kgw_detector import GreenListEngine, GAMMA, CONTEXT_WIDTH

CACHE = HERE / "_cache"
CACHE.mkdir(exist_ok=True)


def green_bits_for_split(split, eng):
    """Return list of (g:int8[n], first_scored) per doc, cached to disk."""
    fp = CACHE / f"green_{split}.npz"
    rows = data.load(split)
    if fp.exists():
        d = np.load(fp, allow_pickle=True)
        gs = list(d["gs"])
        return rows, gs
    t = time.time()
    gs = []
    for i, r in enumerate(rows):
        g, fs = eng.green_bits(r["token_ids"])
        gs.append(g)
    np.savez_compressed(fp, gs=np.array(gs, dtype=object))
    print(f"  computed green bits {split}: {len(rows)} docs in {time.time()-t:.1f}s, cache={len(eng._cache)}")
    return rows, gs


def windowed_z(g, half, gamma=GAMMA):
    """Centered sliding-window z of green fraction. g:int8[n], first 3 unscored (0).
    Uses only scored positions (>=CONTEXT_WIDTH-1) inside each window."""
    n = len(g)
    scored = np.zeros(n, dtype=np.float64)
    scored[CONTEXT_WIDTH - 1:] = 1.0
    gs = g.astype(np.float64) * scored
    cs_g = np.concatenate([[0.0], np.cumsum(gs)])
    cs_m = np.concatenate([[0.0], np.cumsum(scored)])
    idx = np.arange(n)
    a = np.clip(idx - half, 0, n)
    b = np.clip(idx + half + 1, 0, n)
    green = cs_g[b] - cs_g[a]
    cnt = cs_m[b] - cs_m[a]
    denom = np.sqrt(np.maximum(cnt, 1e-9) * gamma * (1 - gamma))
    z = (green - gamma * cnt) / denom
    z[cnt < 1] = 0.0
    return z


def evaluate_z(rows, gs, half, fpr=0.001):
    S, Y = [], []
    for r, g in zip(rows, gs):
        z = windowed_z(g, half)
        S.append(z); Y.append(np.asarray(r["labels"]))
    s = np.concatenate(S); y = np.concatenate(Y)
    return metric.tpr_at_fpr(s, y, fpr)


if __name__ == "__main__":
    eng = GreenListEngine()
    tr_rows, tr_g = green_bits_for_split("train", eng)
    va_rows, va_g = green_bits_for_split("validation", eng)

    # --- span-level signal characterization on validation ---
    print("\n=== per-span green fraction (validation) ===")
    span_fracs = []
    clean_frac_all = []
    for r, g in zip(va_rows, va_g):
        lab = np.asarray(r["labels"]); n = len(lab)
        sc = np.zeros(n, bool); sc[CONTEXT_WIDTH - 1:] = True
        # runs
        runs = []
        s0 = 0
        for i in range(1, n + 1):
            if i == n or lab[i] != lab[i - 1]:
                runs.append((lab[s0], s0, i)); s0 = i
        for v, a, b in runs:
            m = sc[a:b]
            if m.sum() < 5:
                continue
            frac = g[a:b][m].mean()
            if v == 1:
                span_fracs.append(frac)
            else:
                clean_frac_all.append(frac)
    span_fracs = np.array(span_fracs); clean_frac_all = np.array(clean_frac_all)
    print(f"  watermarked spans: n={len(span_fracs)}  green-frac quantiles "
          f"10/25/50/75/90 = {np.percentile(span_fracs,[10,25,50,75,90]).round(3)}")
    print(f"  clean spans:       n={len(clean_frac_all)}  green-frac quantiles "
          f"10/25/50/75/90 = {np.percentile(clean_frac_all,[10,25,50,75,90]).round(3)}")
    # estimate KGW fraction of watermarked spans: those with frac > 0.35 (clearly above gamma)
    kgw_like = (span_fracs > 0.35).mean()
    print(f"  watermarked spans with green-frac>0.35 (KGW-like): {kgw_like:.1%}")

    # --- window sweep ---
    print("\n=== window sweep: validation TPR@0.1%FPR ===")
    best = (-1, None)
    for half in [5, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100, 125, 150]:
        tpr = evaluate_z(va_rows, va_g, half)
        w = 2 * half + 1
        marker = ""
        if tpr > best[0]:
            best = (tpr, half); marker = "  <-- best"
        print(f"  w={w:4d} (half={half:3d}): TPR@0.1%FPR = {tpr:.4f}{marker}")
    print(f"\nBEST: half={best[1]} (w={2*best[1]+1}) TPR@0.1%FPR={best[0]:.4f}")
