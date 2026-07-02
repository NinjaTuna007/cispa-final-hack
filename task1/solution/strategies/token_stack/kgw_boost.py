#!/usr/bin/env python3
"""KGW high-confidence tail boost on entropy-weighted z (validation-first grid).

Keeps zc ranking, adds lam * relu(kgw - c) for KGW-family tokens tg misses.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOLUTION = HERE.parents[1]
sys.path.insert(0, str(SOLUTION))
sys.path.insert(0, str(HERE.parent / "textseal_gumbel_entropy"))
import importlib.util

def _kgw_mod():
    spec = importlib.util.spec_from_file_location("kgw_run", HERE.parent / "kgw" / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_kgw = _kgw_mod()
green_bits_for_split = _kgw.green_bits_for_split
dedup_keep = _kgw.dedup_keep
detector_score = _kgw.detector_score

from common import data, metric, entropy  # noqa: E402
import wm_detect_entropy as we  # noqa: E402

ENT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
H_WIN, T0 = 22, 0.5


def zc_row(row, ent_map):
    did, n = row["document_id"], len(row["token_ids"])
    Hdoc = np.asarray(ent_map.get(did, np.zeros(n)), float)
    det = we.EntropyWeightedDetector({did: Hdoc}, scheme="sqrt", h=H_WIN, t0=T0)
    return det.combined_z(row["token_ids"], did)


def kgw_row(row, g):
    return detector_score(g, dedup_keep(row["token_ids"]))


def main():
    C = [2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
    LAM = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]

    rows, gs = green_bits_for_split("validation")
    ent = entropy.load_entropy("validation", ENT_MODEL)
    zc = np.concatenate([zc_row(r, ent) for r in rows])
    kg = np.concatenate([kgw_row(r, g) for r, g in zip(rows, gs)])
    y = np.concatenate([np.asarray(r["labels"], int) for r in rows])
    base = metric.tpr_at_fpr(zc, y, 0.001)
    print(f"baseline zc val: {base:.4f}\n")

    best = (base, 0.0, 0.0)
    for c in C:
        for lam in LAM:
            s = zc + lam * np.maximum(0.0, kg - c)
            t = metric.tpr_at_fpr(s, y, 0.001)
            mark = " *" if t > best[0] else ""
            if t > best[0]:
                best = (t, c, lam)
            print(f"  c={c:.1f} lam={lam:4.1f}: val={t:.4f}{mark}")
    print(f"\nbest val: {best[0]:.4f} at c={best[1]}, lam={best[2]}")

    if best[0] <= base + 0.003:
        print("no meaningful val lift -> skip submission build")
        return

    c, lam = best[1], best[2]

    # Fit logistic on pooled train+val (same as entropy run.py -- NOT rank norm)
    def pooled_scores(split):
        rows, gs = green_bits_for_split(split)
        ent = entropy.load_entropy(split, ENT_MODEL)
        zc_l, kg_l, y_l = [], [], []
        for r, g in zip(rows, gs):
            z = zc_row(r, ent)
            k = kgw_row(r, g)
            zc_l.append(z)
            kg_l.append(k)
            if "labels" in r:
                y_l.append(np.asarray(r["labels"], int))
        zc_p = np.concatenate(zc_l)
        kg_p = np.concatenate(kg_l)
        s = zc_p + lam * np.maximum(0.0, kg_p - c)
        y_p = np.concatenate(y_l) if y_l else None
        return s, y_p

    s_tr, y_tr = pooled_scores("train")
    s_va, y_va = pooled_scores("validation")
    s_pool = np.concatenate([s_tr, s_va])
    y_pool = np.concatenate([y_tr, y_va])
    a, b = fit_logistic(s_pool, y_pool)

    te_rows = data.load("test")
    te_ent = entropy.load_entropy("test", ENT_MODEL)
    te_rows_g, te_gs = green_bits_for_split("test")
    gmap = {r["document_id"]: g for r, g in zip(te_rows_g, te_gs)}
    out = HERE / "submission_kgw_boost.jsonl"
    with open(out, "w") as fh:
        for r in te_rows:
            z = zc_row(r, te_ent)
            g = gmap[r["document_id"]]
            k = kgw_row(r, g)
            s = z + lam * np.maximum(0.0, k - c)
            sc = calibrate(s, a, b)
            sc = np.round(np.clip(sc, 0, 1), 6)
            fh.write(json.dumps({"document_id": r["document_id"],
                                 "scores": sc.tolist()}, separators=(",", ":")) + "\n")
    print(f"wrote {out} (logistic calib a={a:.4f} b={b:.4f})")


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


if __name__ == "__main__":
    main()
