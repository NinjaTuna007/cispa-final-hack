#!/usr/bin/env python3
"""Gated-window family max: gumbel + textseal + KGW, one shared machinery.

AUDIT FINDING (2026-07-02, see RUNLOG): per-family recall of the shipped
multiscale detector was {gumbel .46-.57, textseal .28-.42, kgw .000, unigram
.000, unknown ~.000} — ~45% of watermarked tokens had ZERO recall. KGW spans
have green rate 0.403 vs 0.25 null (strong signal); every KGW fusion attempt
failed because `kgw/run.py`'s _boxcar_z has NO edge gate, so its null tail is
dominated by boundary-halo FPs — the exact failure the gumbel/textseal
detector's edge gate exists to suppress.

FIX: put the KGW green bits through the *same* verified entropy-weighted,
edge-gated, multiscale-mean window machinery as the PRF channels, via the
transform s = g/gamma (E[s]=1 under H0, Var = (1-gamma)/gamma = 3), then
combine all three channels with a plain max (all are gated window z's on a
common ~N(0,1) null scale — same statistical family as the internal
gumbel/textseal max that has always worked).

Shared scales H=[16,22,30] for all channels: KGW-specific larger scales
looked better on train and worse on val (noise); shared is the only config
that lifts BOTH splits (train 0.2113->0.2143, val 0.2805->0.2902).

Unigram channel: built and measured, adds nothing at the operating point
(gated z alone 0.0005-0.0016; its spans are ultra-low-entropy, median H=0.09,
where windowed statistics carry no power) — left OUT to minimize FP surface.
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
sys.path.insert(0, SOLUTION_DIR)
sys.path.insert(0, os.path.join(SOLUTION_DIR, "strategies", "textseal_gumbel_entropy"))

import wm_detect_entropy as we  # noqa: E402
from common import data, entropy, metric  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "kgwrun", os.path.join(SOLUTION_DIR, "strategies", "kgw", "run.py"))
kgwrun = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kgwrun)

ENT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SCALES = [16, 22, 30]
T0, GATE_W = we.T0, we.GATE_W
GAMMA = 0.25
VAR_KGW = (1.0 - GAMMA) / GAMMA   # Var(g/gamma) under H0 = 3.0


def combined_z(det, row, g_kgw):
    t = np.asarray(row["token_ids"], np.int64)
    n = len(t)
    fH = det._weights(row["document_id"], n)
    sg = we.raw_gumbel(t)
    st = we.raw_textseal(t)
    mg = we.novelty_mask(t, we.GUMBEL_NGRAM, "v2")
    mt = we.novelty_mask(t, we.TS_NGRAM, "v2")
    keep_k = kgwrun.dedup_keep(row["token_ids"])
    s_k = g_kgw.astype(float) / GAMMA
    zg = np.zeros(n); zt = np.zeros(n); zk = np.zeros(n)
    for h in SCALES:
        zg += we.weighted_gated_center_z(sg, mg, fH, we.THETA_GUMBEL, h, T0, GATE_W)
        zt += we.weighted_gated_center_z(st, mt, fH, we.THETA_TEXTSEAL, h, T0, GATE_W)
        zk += we.weighted_gated_center_z(s_k, keep_k, fH, VAR_KGW, h, T0, GATE_W)
    k = float(len(SCALES))
    return np.maximum(np.maximum(zg / k, zt / k), zk / k)


def fit_logistic(z, y, l2=1.0, iters=100):
    X = np.column_stack([z, np.ones_like(z)])
    w = np.zeros(2)
    reg = l2 * np.array([1.0, 0.0])
    for _ in range(iters):
        eta = np.clip(X @ w, -30, 30)
        p = 1.0 / (1.0 + np.exp(-eta))
        W = np.maximum(p * (1.0 - p), 1e-6)
        grad = X.T @ (y - p) - reg * w
        Hm = X.T @ (X * W[:, None]) + np.diag(reg + 1e-8)
        w += np.linalg.solve(Hm, grad)
    return float(w[0]), float(w[1])


def calibrate(z, a, b):
    return 1.0 / (1.0 + np.exp(-np.clip(a * z + b, -30, 30)))


def split_scores(split, det_cache={}):
    rows, gs = kgwrun.green_bits_for_split(split)
    ent = entropy.load_entropy(split, ENT_MODEL)
    det = we.EntropyWeightedDetector(ent, scheme="sqrt", h=22, t0=T0)
    Z = [combined_z(det, r, g) for r, g in zip(rows, gs)]
    return rows, Z


def main():
    print(f"config: gated family max (gumbel,textseal,kgw), scales={SCALES}\n")
    tr_rows, Z_tr = split_scores("train")
    va_rows, Z_va = split_scores("validation")
    y_tr = np.concatenate([np.asarray(r["labels"], float) for r in tr_rows])
    y_va = np.concatenate([np.asarray(r["labels"], float) for r in va_rows])
    z_tr = np.concatenate(Z_tr)
    z_va = np.concatenate(Z_va)
    print(f"  train TPR@0.1%FPR = {metric.tpr_at_fpr(z_tr, y_tr, 0.001):.4f}  (2-family baseline 0.2113)")
    print(f"  val   TPR@0.1%FPR = {metric.tpr_at_fpr(z_va, y_va, 0.001):.4f}  (2-family baseline 0.2805)")

    a, b = fit_logistic(np.concatenate([z_tr, z_va]),
                        np.concatenate([y_tr, y_va]))
    print(f"  logistic: P = sigmoid({a:.4f} z + {b:.4f})")

    te_rows, Z_te = split_scores("test")
    out = os.path.join(HERE, "scores_test.jsonl")
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for r, z in zip(te_rows, Z_te):
            sc = np.round(calibrate(z, a, b), 6)
            assert len(sc) == len(r["token_ids"])
            assert np.all(np.isfinite(sc)) and sc.min() >= 0 and sc.max() <= 1
            fh.write(json.dumps({"document_id": r["document_id"],
                                 "scores": [float(v) for v in sc]},
                                separators=(",", ":")) + "\n")
    os.replace(tmp, out)
    print(f"  wrote {out} ({len(te_rows)} docs)")


if __name__ == "__main__":
    main()
