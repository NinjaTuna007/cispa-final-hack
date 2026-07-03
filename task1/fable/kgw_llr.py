"""Exact per-position KGW / Unigram LLR features from kgw_cache (Modal S_g/S_u).

KGW:     LLR = delta*g - log(1 + (e^delta - 1) * S_g),  delta=1.5
         null: E = delta*S_g - log(...),  Var = S_g(1-S_g) delta^2
Unigram: LLR = 1*g_u - log(1 + (e - 1) * S_u), strength=1.0
Centered windowed z per channel (multi-scale).
"""
from __future__ import annotations
from pathlib import Path
import numpy as np

from emp_llr import _centered_win_z

import os
HERE = Path(__file__).resolve().parent
KC = HERE / os.environ.get("FABLE_KGW_DIR", "kgw_cache")
DELTA = 1.5
DU = 1.0

HALVES = (8, 16, 24, 32, 48, 80)


def merge_shards(split):
    dst = KC / f"{split}.npz"
    if dst.exists():
        return
    shards = sorted(KC.glob(f"{split}_shard*.npz"))
    assert shards, f"no shards for {split}"
    merged = {}
    for s in shards:
        z = np.load(s)
        merged.update({k: z[k] for k in z.files})
    np.savez_compressed(dst, **merged)
    print(f"merged {len(shards)} -> {dst} ({len(merged)} docs)")


def attach_kgw_mass(docs, split_of):
    zs = {}
    for sp in set(split_of.values()):
        merge_shards(sp)
        zs[sp] = np.load(KC / f"{sp}.npz")
    for d in docs:
        F = zs[split_of[d["id"]]][d["id"]].astype(np.float32)
        assert len(F) == d["n"]
        d["Sg"] = np.clip(F[:, 0], 0.005, 0.995)
        d["Su"] = np.clip(F[:, 1], 0.005, 0.995)


S_EDGES = np.array([0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.45, 0.6, 0.8, 1.01])
NS = len(S_EDGES) - 1


def _sbin(S):
    return np.clip(np.searchsorted(S_EDGES, S, "right") - 1, 0, NS - 1)


def fit_calib(docs, zmin=2.0):
    """Empirical green rates per S_g-bin: p0 (clean) / p1 (kgw spans); same for
    unigram over S_u-bins. Theory-smoothed priors."""
    from emp_llr import spans_of as _sp
    mid = 0.5 * (S_EDGES[:-1] + S_EDGES[1:])
    pri1 = np.exp(DELTA) * mid / (np.exp(DELTA) * mid + 1 - mid)
    c0 = mid * 8; n0 = np.full(NS, 8.0)        # prior: p0 = S (8 pseudo-counts)
    c1 = pri1 * 8; n1 = np.full(NS, 8.0)
    pu1 = np.exp(DU) * mid / (np.exp(DU) * mid + 1 - mid)
    cu0 = mid * 8; nu0 = np.full(NS, 8.0)
    cu1 = pu1 * 8; nu1 = np.full(NS, 8.0)
    for d in docs:
        sb = _sbin(d["Sg"]); su = _sbin(d["Su"])
        cl = (d["y"] == 0)
        m = cl & d["mk"]
        np.add.at(c0, sb[m], d["gk"][m]); np.add.at(n0, sb[m], 1.0)
        np.add.at(cu0, su[cl], d["gu"][cl]); np.add.at(nu0, su[cl], 1.0)
        for (i, j) in _sp(d["y"], 1):
            mk = d["mk"][i:j]
            if mk.sum() < 5:
                continue
            zk = (d["gk"][i:j][mk].mean() - 0.25) / np.sqrt(0.1875 / mk.sum())
            zu = (d["gu"][i:j].mean() - 0.5) / np.sqrt(0.25 / (j - i))
            m1 = d["mg"][i:j]; m2 = d["mt"][i:j]
            zg = ((d["sg"][i:j][m1].mean() - 1) / np.sqrt(1 / max(m1.sum(), 1))) if m1.any() else -9
            zt = ((d["st"][i:j][m2].mean() - 1) / np.sqrt(.5 / max(m2.sum(), 1))) if m2.any() else -9
            if zk > zmin and zk >= max(zg, zt):
                np.add.at(c1, sb[i:j][mk], d["gk"][i:j][mk]); np.add.at(n1, sb[i:j][mk], 1.0)
            if zu > zmin and zu >= max(zg, zt, zk):
                np.add.at(cu1, su[i:j], d["gu"][i:j]); np.add.at(nu1, su[i:j], 1.0)
    clipq = lambda a: np.clip(a, 0.01, 0.99)
    return (clipq(c0 / n0), clipq(c1 / n1), clipq(cu0 / nu0), clipq(cu1 / nu1))


def doc_exact_features(d, calib=None):
    out = {}
    Sg = d["Sg"]; Su = d["Su"]
    if calib is not None:
        p0 = calib[0][_sbin(Sg)]; p1 = calib[1][_sbin(Sg)]
        q0 = calib[2][_sbin(Su)]; q1 = calib[3][_sbin(Su)]
    else:
        ed = np.exp(DELTA)
        p0 = Sg; p1 = ed * Sg / (ed * Sg + 1 - Sg)
        eu = np.exp(DU)
        q0 = Su; q1 = eu * Su / (eu * Su + 1 - Su)
    # KGW bernoulli LLR with per-position rates
    lk = np.where(d["gk"] > 0.5, np.log(p1 / p0), np.log((1 - p1) / (1 - p0)))
    muk = p0 * np.log(p1 / p0) + (1 - p0) * np.log((1 - p1) / (1 - p0))
    vark = (p0 * np.log(p1 / p0) ** 2 +
            (1 - p0) * np.log((1 - p1) / (1 - p0)) ** 2 - muk ** 2) + 1e-6
    mask_k = d["mk"] & (Sg > 0.006)
    out["xk"] = np.where(mask_k, lk - muk, 0.0)
    lu = np.where(d["gu"] > 0.5, np.log(q1 / q0), np.log((1 - q1) / (1 - q0)))
    muu = q0 * np.log(q1 / q0) + (1 - q0) * np.log((1 - q1) / (1 - q0))
    varu = (q0 * np.log(q1 / q0) ** 2 +
            (1 - q0) * np.log((1 - q1) / (1 - q0)) ** 2 - muu ** 2) + 1e-6
    mask_u = Su > 0.006
    out["xu"] = np.where(mask_u, lu - muu, 0.0)
    for h in HALVES:
        out[f"xkz_{h}"] = _centered_win_z(lk, mask_k, muk, vark, h)
        out[f"xuz_{h}"] = _centered_win_z(lu, mask_u, muu, varu, h)
    return out


def build_matrix(docs, cols=None, calib=None):
    rows = []
    for d in docs:
        f = doc_exact_features(d, calib=calib)
        if cols is None:
            cols = list(f.keys())
        rows.append(np.stack([f[c] for c in cols], 1).astype(np.float32))
    return np.concatenate(rows, 0), cols


if __name__ == "__main__":
    import emp_llr
    from lab import tpr_at_fpr
    docs = emp_llr.load_docs("train") + emp_llr.load_docs("validation")
    split_of = {d["id"]: ("train" if d["id"].startswith("train") else "validation")
                for d in docs}
    attach_kgw_mass(docs, split_of)
    y = np.concatenate([d["y"] for d in docs])
    Xk, cols = build_matrix(docs)
    print("single-feature pooled TPR@0.1% (no fitting -> honest):")
    for i, c in enumerate(cols):
        print(f"  {c:8s}: {tpr_at_fpr(Xk[:, i], y):.4f}")
