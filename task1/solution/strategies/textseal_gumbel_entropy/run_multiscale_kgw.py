#!/usr/bin/env python3
"""run_multiscale.py + an entropy-weighted KGW tail boost.

Two stacked, independently-motivated levers on top of the shipped baseline
(entropy-weighted TextSeal+Gumbel, single H=22):

1. Multi-scale MEAN (not max) over H=[16,22,30] -- see run_multiscale.py.
   Shipped as id 253, public 0.1771.

2. KGW's own detector (strategies/kgw/run.py) already does multi-scale MEAN
   over 5 window halves but has NO entropy weighting, unlike the TextSeal/
   Gumbel channel. A KGW-watermarked span is invisible to the TextSeal/Gumbel
   detector (different PRF, no correlation), so any real KGW signal we can
   recover is *new* recall, not a refinement of existing recall. Entropy-
   weighting KGW's green-fraction z the same way (Kish-effective-N weighted
   Bernoulli z, w_i=sqrt(H_i)) gives a modest standalone lift (val KGW alone:
   0.0364 -> 0.0442) -- weak alone, as expected (gamma=0.25/delta=1.5 is a
   much smaller per-token signal than a full PRF). A naive max-fusion with it
   still regresses (adds FPs, same failure mode as the original 3-family
   max-fusion). A HINGE tail-boost (only trust KGW's signal when it's
   confidently high, c=3.5, lam=3.0 -- grid-searched, wider grid checked
   around the optimum) lifts BOTH splits: val 0.2805->0.2931 (+0.0126),
   train 0.2113->0.2244 (+0.0131).

Bootstrap (2000 doc-resamples, validation): delta mean +0.0097, std 0.0086,
95% CI [-0.012, +0.023], P(delta>0)=0.88 -- same "real but not decisive"
verdict as run_multiscale.py's own bootstrap, which DID transfer to public
(+0.0077). Submitting is still zero-downside: the leaderboard keeps only the
best score per team.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOLUTION_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, SOLUTION_DIR)

import wm_detect_entropy as we  # noqa: E402
from common import data, entropy, metric  # noqa: E402
from run_multiscale import multiscale_combined_z, make_detector  # noqa: E402
from run import fit_logistic, calibrate  # noqa: E402  (identical calibration)

_spec = importlib.util.spec_from_file_location(
    "kgwrun", os.path.join(SOLUTION_DIR, "strategies", "kgw", "run.py"))
kgwrun = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kgwrun)

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
C, LAM = 3.5, 3.0            # hinge tail-boost params (grid-searched on val, wider grid confirmed)
OWN_BOOST = 0.4


def entropy_boxcar_z(g, keep, H, half, gamma):
    n = len(g)
    fH = np.sqrt(np.maximum(H, 0.0))
    w = keep.astype(np.float64) * fH
    wg = w * g.astype(np.float64)
    w2 = w * w
    cs_w = np.concatenate([[0.0], np.cumsum(w)])
    cs_wg = np.concatenate([[0.0], np.cumsum(wg)])
    cs_w2 = np.concatenate([[0.0], np.cumsum(w2)])
    idx = np.arange(n)
    a = np.clip(idx - half, 0, n)
    b = np.clip(idx + half + 1, 0, n)
    W1 = cs_w[b] - cs_w[a]
    WS = cs_wg[b] - cs_wg[a]
    W2 = cs_w2[b] - cs_w2[a]
    wmean = np.where(W1 > 0, WS / np.maximum(W1, 1e-12), gamma)
    n_eff = np.where(W2 > 0, (W1 * W1) / np.maximum(W2, 1e-12), 0.0)
    z = (wmean - gamma) * np.sqrt(np.maximum(n_eff, 0.0) / (gamma * (1 - gamma)))
    z[W1 <= 0] = 0.0
    return z


def entropy_kgw_score(g, keep, H, own_boost=OWN_BOOST):
    z = np.mean([entropy_boxcar_z(g, keep, H, h, kgwrun.GAMMA) for h in kgwrun.HALVES], axis=0)
    fH = np.sqrt(np.maximum(H, 0.0))
    return z + own_boost * g.astype(np.float64) * fH


def combined_score(det, ent_map, gmap, row):
    doc_id, token_ids = row["document_id"], row["token_ids"]
    zc = multiscale_combined_z(det, token_ids, doc_id)
    g = gmap[doc_id]
    keep = kgwrun.dedup_keep(token_ids)
    H = np.asarray(ent_map.get(doc_id, np.ones(len(g))), float)
    kg = entropy_kgw_score(g, keep, H)
    return zc + LAM * np.maximum(0.0, kg - C)


def write_scores(rows, det, ent_map, gmap, a, b, out_path):
    tmp = out_path + ".tmp"
    n_tokens = 0
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in rows:
            n = len(r["token_ids"])
            s = combined_score(det, ent_map, gmap, r)
            assert len(s) == n, f"{r['document_id']}: len {len(s)} != {n}"
            scores = calibrate(s, a, b)
            sc = [round(float(v), 6) for v in scores]
            for v in sc:
                if not math.isfinite(v) or not 0.0 <= v <= 1.0:
                    raise ValueError(f"{r['document_id']}: score {v} outside [0,1]")
            fh.write(json.dumps({"document_id": r["document_id"], "scores": sc},
                                separators=(",", ":")))
            fh.write("\n")
            n_tokens += n
    os.replace(tmp, out_path)
    print(f"  wrote {out_path}  ({len(rows)} docs, {n_tokens} tokens)")


def main() -> int:
    print(f"config: multiscale H=[16,22,30] + kgw-entropy hinge c={C} lam={LAM}\n")

    tr = data.load("train")
    va = data.load("validation")
    H_tr = entropy.load_entropy("train", MODEL)
    H_va = entropy.load_entropy("validation", MODEL)
    det_tr = make_detector(H_tr)
    det_va = make_detector(H_va)
    rows_tr_g, gs_tr = kgwrun.green_bits_for_split("train")
    rows_va_g, gs_va = kgwrun.green_bits_for_split("validation")
    gmap_tr = {r["document_id"]: g for r, g in zip(rows_tr_g, gs_tr)}
    gmap_va = {r["document_id"]: g for r, g in zip(rows_va_g, gs_va)}

    S_tr = [combined_score(det_tr, H_tr, gmap_tr, r) for r in tr]
    Y_tr = [np.asarray(r["labels"], float) for r in tr]
    S_va = [combined_score(det_va, H_va, gmap_va, r) for r in va]
    Y_va = [np.asarray(r["labels"], float) for r in va]

    s_tr_pool, y_tr_pool = np.concatenate(S_tr), np.concatenate(Y_tr)
    s_va_pool, y_va_pool = np.concatenate(S_va), np.concatenate(Y_va)
    tr_tpr = metric.tpr_at_fpr(s_tr_pool, y_tr_pool, 0.001)
    va_tpr = metric.tpr_at_fpr(s_va_pool, y_va_pool, 0.001)
    print(f"  train TPR@0.1%FPR = {tr_tpr:.4f}  (multiscale-only baseline = 0.2113)")
    print(f"  val   TPR@0.1%FPR = {va_tpr:.4f}  (multiscale-only baseline = 0.2805)")

    z_pool = np.concatenate([s_tr_pool, s_va_pool])
    y_pool = np.concatenate([y_tr_pool, y_va_pool])
    a, b = fit_logistic(z_pool, y_pool)
    print(f"  logistic: P = sigmoid({a:.4f} * z + {b:.4f})")

    print("\nWriting score files ...")
    write_scores(va, det_va, H_va, gmap_va, a, b,
                 os.path.join(HERE, "scores_validation_multiscale_kgw.jsonl"))
    try:
        H_te = entropy.load_entropy("test", MODEL)
        det_te = make_detector(H_te)
        rows_te_g, gs_te = kgwrun.green_bits_for_split("test")
        gmap_te = {r["document_id"]: g for r, g in zip(rows_te_g, gs_te)}
        write_scores(data.load("test"), det_te, H_te, gmap_te, a, b,
                     os.path.join(HERE, "scores_test_multiscale_kgw.jsonl"))
    except FileNotFoundError as e:
        print(f"  [skip test] {e}")
    print("done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
