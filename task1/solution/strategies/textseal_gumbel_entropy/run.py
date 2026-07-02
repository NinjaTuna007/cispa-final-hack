#!/usr/bin/env python3
"""Entropy-WEIGHTED TextSeal + Gumbel-Max per-token watermark localizer (task1).

Regenerates scores_validation.jsonl and scores_test.jsonl. Runnable as
`python run.py` from this folder OR from the repo root. GPU-FREE: consumes only
the cached per-token entropies (`common/entropy_cache/Qwen2.5-0.5B-Instruct`);
no model / tokenizer / GPU is ever loaded.

Method (see REPORT.md): identical to strategies/textseal_gumbel (exact verified
PRF, global v2 dedup, edge-gated centered window, max-combine of the two
families) EXCEPT the windowed mean is entropy-WEIGHTED. Each novel token i gets
weight w_i = sqrt(H_i) (H_i = proxy per-token entropy); the window statistic is
the weighted mean of s_i with Kish effective count n_eff = (Σw)^2/Σw^2, so it
stays ~N(0,1) under H0. Low-entropy tokens (which carry ~no watermark signal
even when watermarked) are down-weighted; high-entropy tokens dominate.

Winner on validation (re-tuned): w=sqrt(H), window half-width H=22, gate t0=0.5.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOLUTION_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))   # task1/solution
sys.path.insert(0, HERE)
sys.path.insert(0, SOLUTION_DIR)

import wm_detect_entropy as we  # noqa: E402
from common import data, harness, entropy  # noqa: E402

# --- shipped configuration (validation-tuned; see REPORT.md) ---------------- #
MODEL = "Qwen/Qwen2.5-7B-Instruct"   # true generator entropy (cluster-computed); beats 0.5B proxy
SCHEME = "sqrt"        # w_i = sqrt(H_i)  (concave -- TextSeal's best; beat linear/H^2)
NORM = "doc"           # irrelevant for pure sqrt (scale-invariant); kept explicit
H_WIN = 24             # window half-width re-tuned on val for 7B entropy (0.5B was 22)
T0 = 0.5               # edge-gate margin (unchanged from baseline)


def fit_logistic(z: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 100):
    """1-feature logistic P = sigmoid(a*z + b) via IRLS (numpy only). Monotonic
    in z (a>0), so it does NOT change the rank-based TPR@FPR metric; it only
    turns the z statistic into a calibrated [0,1] probability."""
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


def calibrate(z: np.ndarray, a: float, b: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(a * z + b, -30, 30)))


def make_detector(entropy_map):
    return we.EntropyWeightedDetector(entropy_map, scheme=SCHEME, norm=NORM,
                                      h=H_WIN, t0=T0)


def write_scores(rows, det, a, b, out_path):
    """One JSON object per doc: document_id, scores (calibrated [0,1]),
    raw (combined weighted z). Validates length + [0,1] before writing."""
    tmp = out_path + ".tmp"
    n_tokens = 0
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in rows:
            n = len(r["token_ids"])
            z = det.combined_z(r["token_ids"], r["document_id"])
            assert len(z) == n, f"{r['document_id']}: z len {len(z)} != {n}"
            scores = calibrate(z, a, b)
            sc = [float(v) for v in scores]
            rawf = [float(v) for v in z]
            for v in sc:
                if not math.isfinite(v) or not 0.0 <= v <= 1.0:
                    raise ValueError(f"{r['document_id']}: score {v} outside [0,1]")
            fh.write(json.dumps({"document_id": r["document_id"],
                                 "scores": sc, "raw": rawf},
                                separators=(",", ":")))
            fh.write("\n")
            n_tokens += n
    os.replace(tmp, out_path)
    print(f"  wrote {out_path}  ({len(rows)} docs, {n_tokens} tokens)")
    return n_tokens


def main() -> int:
    print(f"config: w={SCHEME}(H) norm={NORM} H={H_WIN} t0={T0} "
          f"entropy={MODEL}\n")

    tr = data.load("train")
    va = data.load("validation")
    H_tr = entropy.load_entropy("train", MODEL)
    H_va = entropy.load_entropy("validation", MODEL)
    det_tr = make_detector(H_tr)
    det_va = make_detector(H_va)

    print("Fitting logistic calibration on pooled train+val ...")
    Z, Y = [], []
    for r in tr:
        Z.append(det_tr.combined_z(r["token_ids"], r["document_id"]))
        Y.append(np.asarray(r["labels"], dtype=float))
    for r in va:
        Z.append(det_va.combined_z(r["token_ids"], r["document_id"]))
        Y.append(np.asarray(r["labels"], dtype=float))
    z_pool = np.concatenate(Z)
    y_pool = np.concatenate(Y)
    a, b = fit_logistic(z_pool, y_pool)
    print(f"  logistic: P = sigmoid({a:.4f} * z + {b:.4f})")
    for zz in (0.0, 2.5, 4.0, 6.0):
        print(f"    P(z={zz:>4}) = {calibrate(np.array([zz]), a, b)[0]:.4f}")

    def score_doc(row):
        return calibrate(det_va.combined_z(row["token_ids"], row["document_id"]),
                         a, b).tolist()

    print("\nValidation metric (shared harness):")
    tpr = harness.evaluate(score_doc, "validation")
    harness.sweep_threshold_report(score_doc, "validation")
    print(f"  baseline (unweighted, textseal_gumbel) val TPR@0.1%FPR = 0.2336")
    print(f"  entropy-weighted val TPR@0.1%FPR      = {tpr:.4f}  "
          f"(delta {tpr-0.2336:+.4f})")

    print("\nWriting score files ...")
    write_scores(va, det_va, a, b, os.path.join(HERE, "scores_validation.jsonl"))
    try:
        H_te = entropy.load_entropy("test", MODEL)
        det_te = make_detector(H_te)
        write_scores(data.load("test"), det_te, a, b,
                     os.path.join(HERE, "scores_test.jsonl"))
    except FileNotFoundError as e:
        print(f"  [skip test] {e}\n  (re-run once test.npz exists)")
    print("done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
