#!/usr/bin/env python3
"""blend12: blend8 reference + new-channel candidates {condrank, condsig, m3}.

blend8 (id 1149, public 0.4678, our best) = {plain, cond, joint, condfam w3,
flat_A, flat_B, flat_M2} w=[1,1,1,3,1,1,1]. Candidates add ONE new member at
weights {1,2} (lesson: new members must bring new signal, not re-weighting).
Gate: train >= max_train - 0.015, then max val; also prints b8_ref so the
caller can compare. Writes scores_test_hsmm_blend12.jsonl for the winner
ONLY if it beats b8_ref on val (else writes nothing).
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

PKL_MEMBERS = ["plain", "cond", "joint", "condfam", "condfam64", "condfamt12",
               "condrank", "condsig", "m3", "cond_fa10", "cond_fa20",
               "cond_em05", "condmar"]


def zn(sl):
    pool = np.concatenate(sl)
    m, s = pool.mean(), pool.std() + 1e-12
    return [(np.asarray(x, float) - m) / s for x in sl]


def load_members():
    out = {}
    for m in PKL_MEMBERS:
        fp = f"/tmp/hsmm_cache/{m}.pkl"
        if not os.path.exists(fp):
            print(f"  (member {m} missing, skipped)")
            continue
        with open(fp, "rb") as fh:
            tr, va, te = pickle.load(fh)
        out[m] = (zn(tr), zn(va), zn(te))
    return out


def flat_arch_members():
    import glob
    groups = {}
    for fp in sorted(glob.glob("/tmp/mega15_cache/*.pkl")):
        arch = os.path.basename(fp).rsplit("_", 1)[0]
        with open(fp, "rb") as fh:
            tr, va, te = pickle.load(fh)
        groups.setdefault(arch, []).append((tr, va, te))
    out = {}
    for arch, runs in groups.items():
        zs = [tuple(zn(x) for x in run) for run in runs]
        agg = []
        for split_i in range(3):
            docs = [np.mean([z[split_i][d] for z in zs], axis=0)
                    for d in range(len(zs[0][split_i]))]
            agg.append(zn(docs))
        out["flat_" + arch] = tuple(agg)
    return out


def blend(members, names, weights, split_i):
    w = np.asarray(weights, float)
    w = w / w.sum()
    n_docs = len(members[names[0]][split_i])
    return [sum(wi * members[nm][split_i][d] for wi, nm in zip(w, names))
            for d in range(n_docs)]


def tpr(sl, rows):
    s = np.concatenate(sl)
    y = np.concatenate([np.asarray(r["labels"], int) for r in rows])
    return metric.tpr_at_fpr(s, y, 0.001)


def main():
    tr_rows = data.load("train")
    va_rows = data.load("validation")
    M = load_members()
    M.update(flat_arch_members())

    B8_NAMES = ["plain", "cond", "joint", "condfam",
                "flat_A", "flat_B", "flat_M2"]
    B8_W = [1, 1, 1, 3, 1, 1, 1]

    cands = [("b8_ref", B8_NAMES, B8_W)]
    # condfam64 as a REPLACEMENT for condfam (same channel, fp64 extraction)
    if "condfam64" in M:
        cands.append(("b8_fam64", [n if n != "condfam" else "condfam64"
                                   for n in B8_NAMES], B8_W))
    for new in ("condrank", "condsig", "condfamt12", "m3"):
        if new not in M:
            continue
        for w_new in (1, 2):
            cands.append((f"b8+{new}_w{w_new}", B8_NAMES + [new],
                          B8_W + [w_new]))
    # blend12-winner + additions on top
    B12_NAMES, B12_W = B8_NAMES + ["condrank"], B8_W + [2]
    for new in ("condsig", "condfamt12"):
        if new in M:
            cands.append((f"b12+{new}_w1", B12_NAMES + [new], B12_W + [1]))
    # two-new-member combos at w1 each
    for a, b in (("condrank", "condsig"), ("condsig", "m3"),
                 ("condrank", "m3")):
        if a in M and b in M:
            cands.append((f"b8+{a}+{b}", B8_NAMES + [a, b], B8_W + [1, 1]))

    results = []
    b8 = None
    for name, names, w in cands:
        if any(nm not in M for nm in names):
            continue
        t = tpr(blend(M, names, w, 0), tr_rows)
        v = tpr(blend(M, names, w, 1), va_rows)
        results.append((v, t, name, names, w))
        if name == "b8_ref":
            b8 = (t, v)
        print(f"{name:24s} train {t:.4f}  val {v:.4f}", flush=True)

    tmax = max(r[1] for r in results)
    ok = [r for r in results if r[1] >= tmax - 0.015]
    best = max(ok, key=lambda r: r[0])
    v, t, name, names, w = best
    print(f"\nWINNER {name}: train {t:.4f} val {v:.4f} "
          f"(b8_ref {b8[0]:.4f}/{b8[1]:.4f})")
    if name == "b8_ref" or (b8 and v <= b8[1]):
        print("no candidate beats b8_ref on val -> NOT writing a file")
        return

    te_rows = data.load("test")
    s_te = blend(M, names, w, 2)
    flat = np.concatenate(s_te)
    lo, hi = flat.min(), flat.max()
    out = os.path.join(HERE, "scores_test_hsmm_blend12.jsonl")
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
    with open("/tmp/blend12_winner.txt", "w") as fh:
        fh.write(f"{name} train {t:.4f} val {v:.4f} members={names} "
                 f"w={list(w)}\n")


if __name__ == "__main__":
    main()
