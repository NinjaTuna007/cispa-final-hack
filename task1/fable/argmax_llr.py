"""Empirical LLR features from the Modal argmax-match cache.

Cache cols (argmax_cache/<split>.npz, per doc (n,12) float16):
  0 dg_T10 (dgap gumbel T=1, <=0, ==0 iff match)   1 UNUSED
  2 mg_T10  3 mg_T09  4 mg_T08  5 mg_T12
  6 da_T10  7 ma_T10  8 ma_T08  9 db_T10  10 mb_T10  11 mb_T08

Channels:
  gumbel match bit mg (per p-bin Bernoulli LLR, clean rate from clean tokens,
  wm rate from gumbel-classified spans), masked by gumbel novelty.
  textseal (ma,mb) 2x2 joint table per p-bin (clean vs ts spans), masked by ts
  novelty.
Centered windowed z per channel + raw bits for the GBM.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np

import emp_llr
from emp_llr import (P_EDGES, NP_, spans_of, _centered_win_z)

HERE = Path(__file__).resolve().parent
AM = HERE / "argmax_cache"

HALVES = (8, 16, 24, 32, 48)


def attach_argmax(docs, split_of):
    """docs from emp_llr.load_docs; split_of: dict doc_id -> split name."""
    zs = {}
    for sp in set(split_of.values()):
        zs[sp] = np.load(AM / f"{sp}.npz")
    for d in docs:
        F = zs[split_of[d["id"]]][d["id"]].astype(np.float32)
        assert len(F) == d["n"]
        d["am"] = F


def fit_match_tables(docs, zmin=2.0):
    """Returns (g1, g0, T1, T0):
       g1/g0: gumbel match rate per p-bin (wm / clean)
       T1/T0: textseal joint (ma,mb) prob per p-bin, shape (NP_, 2, 2)."""
    g1c = np.full(NP_, 1.0); g1n = np.full(NP_, 2.0)
    g0c = np.full(NP_, 1.0); g0n = np.full(NP_, 2.0)
    T1 = np.ones((NP_, 2, 2)); T0 = np.ones((NP_, 2, 2))
    for d in docs:
        pb = d["pb"]; F = d["am"]
        mg = d["mg"]; mt = d["mt"]
        cl = (d["y"] == 0)
        m = cl & mg
        np.add.at(g0c, pb[m], F[m, 2]); np.add.at(g0n, pb[m], 1.0)
        m = cl & mt
        ma = (F[:, 7] > 0.5).astype(int); mb = (F[:, 10] > 0.5).astype(int)
        np.add.at(T0, (pb[m], ma[m], mb[m]), 1.0)
        for (i, j) in spans_of(d["y"], 1):
            m1 = d["mg"][i:j]; m2 = d["mt"][i:j]
            zg = ((d["sg"][i:j][m1].mean() - 1.0) / np.sqrt(1.0 / max(m1.sum(), 1))) if m1.any() else -9
            zt = ((d["st"][i:j][m2].mean() - 1.0) / np.sqrt(0.5 / max(m2.sum(), 1))) if m2.any() else -9
            if max(zg, zt) < zmin:
                continue
            sel = np.arange(i, j)
            if zg >= zt:
                m = m1
                np.add.at(g1c, pb[sel][m], F[sel][m, 2]); np.add.at(g1n, pb[sel][m], 1.0)
            else:
                m = m2
                np.add.at(T1, (pb[sel][m], ma[sel][m], mb[sel][m]), 1.0)
    g1 = np.clip(g1c / g1n, 0.02, 0.98)
    g0 = np.clip(g0c / g0n, 0.02, 0.98)
    T1 = T1 / T1.sum(axis=(1, 2), keepdims=True)
    T0 = T0 / T0.sum(axis=(1, 2), keepdims=True)
    return g1, g0, T1, T0


def doc_match_features(d, tabs):
    g1, g0, T1, T0 = tabs
    pb = d["pb"]; F = d["am"]
    out = {}
    # gumbel match LLR
    bit = F[:, 2] > 0.5
    lg = np.where(bit, np.log(g1[pb] / g0[pb]), np.log((1 - g1[pb]) / (1 - g0[pb])))
    mu = g0 * np.log(g1 / g0) + (1 - g0) * np.log((1 - g1) / (1 - g0))
    var = (g0 * np.log(g1 / g0) ** 2 +
           (1 - g0) * np.log((1 - g1) / (1 - g0)) ** 2 - mu ** 2) + 1e-6
    # textseal joint LLR
    ma = (F[:, 7] > 0.5).astype(int); mb = (F[:, 10] > 0.5).astype(int)
    lt = np.log(np.maximum(T1[pb, ma, mb], 1e-4) / np.maximum(T0[pb, ma, mb], 1e-4))
    lrat = np.log(np.maximum(T1, 1e-4) / np.maximum(T0, 1e-4))       # (NP,2,2)
    mut = (T0 * lrat).sum(axis=(1, 2))
    vart = (T0 * lrat ** 2).sum(axis=(1, 2)) - mut ** 2 + 1e-6
    out["am_g"] = np.where(d["mg"], lg, 0.0)
    out["am_t"] = np.where(d["mt"], lt, 0.0)
    out["am_dg"] = F[:, 0]
    out["am_dab"] = np.maximum(F[:, 6], F[:, 9])
    for h in HALVES:
        zg = _centered_win_z(lg, d["mg"], mu[pb], var[pb], h)
        zt = _centered_win_z(lt, d["mt"], mut[pb], vart[pb], h)
        out[f"amzg_{h}"] = zg
        out[f"amzt_{h}"] = zt
        out[f"amzmax_{h}"] = np.maximum(zg, zt)
    return out


def build_matrix(docs, tabs, cols=None):
    rows = []
    for d in docs:
        f = doc_match_features(d, tabs)
        if cols is None:
            cols = list(f.keys())
        rows.append(np.stack([f[c] for c in cols], 1).astype(np.float32))
    return np.concatenate(rows, 0), cols


if __name__ == "__main__":
    from lab import tpr_at_fpr
    docs = emp_llr.load_docs("train") + emp_llr.load_docs("validation")
    split_of = {d["id"]: ("train" if d["id"].startswith("train") else "validation")
                for d in docs}
    attach_argmax(docs, split_of)
    y = np.concatenate([d["y"] for d in docs])
    tabs = fit_match_tables(docs)
    np.set_printoptions(precision=3, suppress=True)
    print("gumbel match rate wm :", tabs[0])
    print("gumbel match rate cln:", tabs[1])
    Xm, cols = build_matrix(docs, tabs)
    print("\nfit-on-all single-feature pooled TPR@0.1%:")
    for i, c in enumerate(cols):
        v = tpr_at_fpr(Xm[:, i], y)
        print(f"  {c:12s}: {v:.4f}")
