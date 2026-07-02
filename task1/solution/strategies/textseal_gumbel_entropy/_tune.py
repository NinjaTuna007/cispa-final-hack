#!/usr/bin/env python3
"""Sweep entropy-weighting schemes x normalization x window H on validation.

GPU-free. Precomputes the expensive per-doc PRF scores / dedup masks / entropy
ONCE, then re-scores only the cheap weighted-window statistic for every config,
reporting pooled val TPR@0.1%FPR (rank-based, so raw z == calibrated scores).
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOLUTION_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, SOLUTION_DIR)

import wm_detect_entropy as we                       # noqa: E402
from common import data, metric, entropy             # noqa: E402

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
BASELINE = 0.2336


def precompute(split):
    rows = data.load(split)
    Hmap = entropy.load_entropy(split, MODEL)
    docs = []
    for r in rows:
        t = np.asarray(r["token_ids"], dtype=np.int64)
        did = r["document_id"]
        docs.append(dict(
            id=did,
            sg=we.raw_gumbel(t),
            st=we.raw_textseal(t),
            mg=we.novelty_mask(t, we.GUMBEL_NGRAM, "v2"),
            mt=we.novelty_mask(t, we.TS_NGRAM, "v2"),
            H=np.asarray(Hmap[did], dtype=np.float64),
            y=np.asarray(r["labels"], dtype=int),
        ))
    allH = np.concatenate([d["H"] for d in docs])
    return docs, allH


def make_fH(d, scheme, norm, plo, phi, gate_pct, floor, gstats):
    H = d["H"]
    if scheme == "none":
        return np.ones_like(H)
    if scheme in ("sqrt", "identity", "square"):
        return we.token_weights(H, scheme)
    if scheme == "gate":
        thr = gstats["gate"][gate_pct] if norm == "global" else float(
            np.percentile(H, gate_pct))
        return we.token_weights(H, "gate", gate_thr=thr)
    if norm == "global":
        lo, hi = gstats["lo"][plo], gstats["hi"][phi]
    else:
        lo, hi = float(np.percentile(H, plo)), float(np.percentile(H, phi))
    return we.token_weights(H, scheme, lo=lo, hi=hi, floor=floor)


def eval_cfg(docs, scheme, norm="doc", plo=0.0, phi=100.0, gate_pct=25.0,
             floor=0.1, h=26, t0=0.5, gstats=None):
    Zs, Ys = [], []
    for d in docs:
        fH = make_fH(d, scheme, norm, plo, phi, gate_pct, floor, gstats)
        zg = we.weighted_gated_center_z(d["sg"], d["mg"], fH, we.THETA_GUMBEL, h, t0)
        zt = we.weighted_gated_center_z(d["st"], d["mt"], fH, we.THETA_TEXTSEAL, h, t0)
        Zs.append(np.maximum(zg, zt))
        Ys.append(d["y"])
    return metric.tpr_at_fpr(np.concatenate(Zs), np.concatenate(Ys), 0.001)


def gstats_from(allH):
    ps = [0.0, 1.0, 2.0, 5.0, 95.0, 98.0, 99.0, 100.0]
    lo = {p: float(np.percentile(allH, p)) for p in ps}
    hi = {p: float(np.percentile(allH, p)) for p in ps}
    gate = {p: float(np.percentile(allH, p)) for p in
            (5, 10, 15, 20, 25, 30, 35, 40, 50)}
    return {"lo": lo, "hi": hi, "gate": gate}


def main():
    t0 = time.time()
    docs, allH = precompute("validation")
    gs = gstats_from(allH)
    print(f"precomputed {len(docs)} val docs in {time.time()-t0:.1f}s\n")

    # regression: 'none' must reproduce the 0.2336 baseline exactly
    base = eval_cfg(docs, "none", h=26)
    print(f"[regression] scheme=none  -> {base:.4f}  (target {BASELINE})\n")

    print("=== stage 1: schemes at fixed H=26 ===")
    results = []
    cfgs = [
        ("sqrt",      dict(scheme="sqrt")),
        ("identity",  dict(scheme="identity")),
        ("square",    dict(scheme="square")),
        ("sqrt_norm doc[0,100]",  dict(scheme="sqrt_norm", norm="doc")),
        ("sqrt_norm doc[1,99]",   dict(scheme="sqrt_norm", norm="doc", plo=1, phi=99)),
        ("linear doc[0,100]",     dict(scheme="linear", norm="doc")),
        ("linear doc[1,99]",      dict(scheme="linear", norm="doc", plo=1, phi=99)),
        ("linear global[0,100]",  dict(scheme="linear", norm="global")),
        ("linear global[1,99]",   dict(scheme="linear", norm="global", plo=1, phi=99)),
        ("textseal doc[0,100]",   dict(scheme="textseal", norm="doc")),
        ("textseal doc[1,99]",    dict(scheme="textseal", norm="doc", plo=1, phi=99)),
        ("textseal global[1,99]", dict(scheme="textseal", norm="global", plo=1, phi=99)),
    ]
    for pct in (10, 20, 25, 30, 40, 50):
        cfgs.append((f"gate doc p{pct}", dict(scheme="gate", norm="doc", gate_pct=pct)))
    for pct in (10, 20, 25, 30, 40, 50):
        cfgs.append((f"gate global p{pct}", dict(scheme="gate", norm="global", gate_pct=pct)))
    for name, kw in cfgs:
        tpr = eval_cfg(docs, gstats=gs, h=26, **kw)
        results.append((name, kw, tpr))
        flag = "  <-- beats baseline" if tpr > BASELINE else ""
        print(f"  {name:26s} H=26 -> {tpr:.4f}{flag}")

    results.sort(key=lambda x: -x[2])
    print(f"\ntop-5 @H=26: " + ", ".join(f"{n}={t:.4f}" for n, _, t in results[:5]))

    print("\n=== stage 2: sweep H for the top-4 schemes ===")
    Hgrid = [14, 18, 22, 26, 30, 36, 44, 54]
    best = (None, None, -1.0, None)
    for name, kw, _ in results[:4]:
        row = []
        for h in Hgrid:
            tpr = eval_cfg(docs, gstats=gs, h=h, **kw)
            row.append(tpr)
            if tpr > best[2]:
                best = (name, kw, tpr, h)
        print(f"  {name:26s} " + " ".join(
            f"H{h}={t:.4f}" for h, t in zip(Hgrid, row)))

    print(f"\nBEST: {best[0]}  H={best[3]}  val TPR@0.1%FPR = {best[2]:.4f}  "
          f"(baseline {BASELINE}, delta {best[2]-BASELINE:+.4f})")
    print(f"  cfg = {best[1]}")
    print(f"\ntotal {time.time()-t0:.1f}s")
    return best


if __name__ == "__main__":
    main()
