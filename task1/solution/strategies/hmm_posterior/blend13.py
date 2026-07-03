#!/usr/bin/env python3
"""blend13: randomized coarse-weight search over the full healthy member pool.

Members: HSMM pkls (/tmp/hsmm_cache) + flat arch trio (/tmp/mega15_cache).
Search: N random weight vectors (coarse integers 0-4, sparsity-biased) seeded
around the blend8/blend12 configs. Gate: train >= max_train - 0.015, then max
val; prints the top 10. Writes scores_test_hsmm_blend13.jsonl for the winner
if it beats blend12's val (0.5153).
"""
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOLUTION = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, SOLUTION)
from common import data, metric  # noqa: E402

POOL = ["plain", "cond", "joint", "condfam", "condrank", "condsig",
        "m3", "cond_fa10", "cond_fa20", "cond_em05", "condmar",
        "flat_A", "flat_B", "flat_M2"]
N_RAND = 400
VAL_BAR = 0.5153   # blend12 winner


def zn(sl):
    pool = np.concatenate(sl)
    m, s = pool.mean(), pool.std() + 1e-12
    return [(np.asarray(x, float) - m) / s for x in sl]


def load_all():
    out = {}
    for m in POOL:
        fp = f"/tmp/hsmm_cache/{m}.pkl"
        if os.path.exists(fp):
            with open(fp, "rb") as fh:
                tr, va, te = pickle.load(fh)
            out[m] = (zn(tr), zn(va), zn(te))
    import glob
    groups = {}
    for fp in sorted(glob.glob("/tmp/mega15_cache/*.pkl")):
        arch = os.path.basename(fp).rsplit("_", 1)[0]
        with open(fp, "rb") as fh:
            tr, va, te = pickle.load(fh)
        groups.setdefault(arch, []).append((tr, va, te))
    for arch, runs in groups.items():
        zs = [tuple(zn(x) for x in run) for run in runs]
        agg = []
        for si in range(3):
            docs = [np.mean([z[si][d] for z in zs], axis=0)
                    for d in range(len(zs[0][si]))]
            agg.append(zn(docs))
        out["flat_" + arch] = tuple(agg)
    return out


def stack(M, names, split_i):
    """(n_members, total_tokens) matrix for fast weighted sums."""
    return np.stack([np.concatenate(M[nm][split_i]) for nm in names])


def main():
    tr_rows = data.load("train")
    va_rows = data.load("validation")
    y_tr = np.concatenate([np.asarray(r["labels"], int) for r in tr_rows])
    y_va = np.concatenate([np.asarray(r["labels"], int) for r in va_rows])
    M = load_all()
    names = [n for n in POOL if n in M]
    print("pool:", names)
    S_tr = stack(M, names, 0)
    S_va = stack(M, names, 1)

    def tprs(w):
        w = np.asarray(w, float)
        w = w / w.sum()
        t = metric.tpr_at_fpr(w @ S_tr, y_tr, 0.001)
        v = metric.tpr_at_fpr(w @ S_va, y_va, 0.001)
        return t, v

    idx = {n: i for i, n in enumerate(names)}
    seeds = []
    b8 = np.zeros(len(names)); b12 = np.zeros(len(names))
    for n, w in (("plain", 1), ("cond", 1), ("joint", 1), ("condfam", 3),
                 ("flat_A", 1), ("flat_B", 1), ("flat_M2", 1)):
        if n in idx:
            b8[idx[n]] = w
    b12 = b8.copy()
    if "condrank" in idx:
        b12[idx["condrank"]] = 2
    seeds = [("b8", b8), ("b12", b12)]

    rng = np.random.default_rng(7)
    results = []
    for tag, w in seeds:
        t, v = tprs(w)
        results.append((v, t, tag, w.copy()))
    for k in range(N_RAND):
        base = seeds[k % 2][1].copy()
        # perturb: flip 1-3 coordinates by -1/+1 within [0, 4]
        for _ in range(rng.integers(1, 4)):
            j = rng.integers(0, len(names))
            base[j] = np.clip(base[j] + rng.choice([-1, 1]), 0, 4)
        if base.sum() == 0:
            continue
        t, v = tprs(base)
        results.append((v, t, f"r{k}", base.copy()))

    tmax = max(r[1] for r in results)
    ok = [r for r in results if r[1] >= tmax - 0.015]
    ok.sort(key=lambda r: -r[0])
    print(f"\ntop10 (train gate {tmax:.4f}-0.015):")
    for v, t, tag, w in ok[:10]:
        nz = {names[i]: int(x) for i, x in enumerate(w) if x > 0}
        print(f"  {tag:6s} train {t:.4f} val {v:.4f}  {nz}")
    v, t, tag, w = ok[0]
    if v <= VAL_BAR:
        print(f"\nno candidate beats blend12 val {VAL_BAR} -> no file")
        return
    print(f"\nWINNER {tag}: train {t:.4f} val {v:.4f}")
    te_rows = data.load("test")
    S_te = stack(M, names, 2)
    wn = w / w.sum()
    flat = wn @ S_te
    lo, hi = flat.min(), flat.max()
    out = os.path.join(HERE, "scores_test_hsmm_blend13.jsonl")
    with open(out, "w") as fh:
        i = 0
        for r in te_rows:
            n = len(r["token_ids"])
            sc = np.round((flat[i:i + n] - lo) / (hi - lo + 1e-12), 6)
            i += n
            fh.write(json.dumps({"document_id": r["document_id"],
                                 "scores": [float(x) for x in sc]},
                                separators=(",", ":")) + "\n")
    print(f"wrote {out}")
    nz = {names[i]: int(x) for i, x in enumerate(w) if x > 0}
    with open("/tmp/blend13_winner.txt", "w") as fh:
        fh.write(f"{tag} train {t:.4f} val {v:.4f} {nz}\n")


if __name__ == "__main__":
    main()
