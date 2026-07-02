#!/usr/bin/env python3
"""TextSeal + Gumbel-Max per-token watermark localizer (task1).

Regenerates scores_validation.jsonl and scores_test.jsonl. Runnable as
`python run.py` from this folder OR from the repo root.

Method (see REPORT.md for the full write-up):
  * Exact TextSeal/Gumbel-Max PRF (vectorized numpy, verified bit-for-bit vs the
    repo) recomputes r = PRF(prev-ngram context, observed token, key) per token.
    Per-token score s = -ln(1-r): Exp(1) under H0, elevated where the watermark
    was active. NO language model / tokenizer needed (token_ids are authoritative).
      - Gumbel-Max: key=2004683203, ngram=2, s = -ln(1-r).
      - TextSeal:   dual key (947821031 / 1562881159), ngram=3, alpha=0.5
                    early fusion s = 0.5*(-ln(1-r_a)) + 0.5*(-ln(1-r_b)).
  * Dedup (scoring_method v2, global within doc): score only novel (context,token)
    n-grams. Kills the dominant false-positive source -- repeated n-grams give
    identical high PRF scores that pile up in repetitive/code/formatting regions.
  * Localization: edge-aware "gated-centered" windowed z (half-width H=26). A
    centered window estimates the local mean-shift z; a gate from the two
    half-windows suppresses the boundary halo. Combine the two families by max.
  * Calibration: logistic P(watermarked | z) fit on pooled train+val -> `scores`.
    `raw` is the underlying combined z (for the fusion step).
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

import wm_detect as wd  # noqa: E402
from common import data, harness  # noqa: E402


def fit_logistic(z: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 100):
    """1-feature logistic regression P = sigmoid(a*z + b) via IRLS (numpy only).

    Monotonic in z (a>0), so it does not change the rank-based TPR@FPR metric;
    it just turns the z statistic into a calibrated [0,1] probability."""
    X = np.column_stack([z, np.ones_like(z)])
    w = np.zeros(2)
    reg = l2 * np.array([1.0, 0.0])          # regularize slope only, not intercept
    for _ in range(iters):
        eta = np.clip(X @ w, -30, 30)
        p = 1.0 / (1.0 + np.exp(-eta))
        W = np.maximum(p * (1.0 - p), 1e-6)
        grad = X.T @ (y - p) - reg * w
        H = X.T @ (X * W[:, None]) + np.diag(reg + 1e-8)
        step = np.linalg.solve(H, grad)
        w += step
        if np.max(np.abs(step)) < 1e-9:
            break
    return float(w[0]), float(w[1])


def calibrate(z: np.ndarray, a: float, b: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(a * z + b, -30, 30)))


def write_scores(rows, a: float, b: float, out_path: str) -> int:
    """Write one JSON object per doc: document_id, scores (calibrated [0,1]),
    raw (combined z). Validates the length + [0,1] contract before writing."""
    tmp = out_path + ".tmp"
    n_tokens = 0
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in rows:
            n = len(r["token_ids"])
            z = wd.combined_z(r["token_ids"])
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
    print("Fitting logistic calibration on pooled train+val ...")
    tr = data.load("train")
    va = data.load("validation")
    Z, Y = [], []
    for r in tr + va:
        Z.append(wd.combined_z(r["token_ids"]))
        Y.append(np.asarray(r["labels"], dtype=float))
    z_pool = np.concatenate(Z)
    y_pool = np.concatenate(Y)
    a, b = fit_logistic(z_pool, y_pool)
    print(f"  logistic: P = sigmoid({a:.4f} * z + {b:.4f})")
    for zz in (0.0, 2.5, 4.0, 6.0):
        print(f"    P(z={zz:>4}) = {calibrate(np.array([zz]), a, b)[0]:.4f}")

    # official metric on validation via the shared harness (validates contract)
    def score_doc(row):
        return calibrate(wd.combined_z(row["token_ids"]), a, b).tolist()

    print("\nValidation metric (shared harness):")
    harness.evaluate(score_doc, "validation")
    harness.sweep_threshold_report(score_doc, "validation")

    print("\nWriting score files ...")
    write_scores(va, a, b, os.path.join(HERE, "scores_validation.jsonl"))
    write_scores(data.load("test"), a, b, os.path.join(HERE, "scores_test.jsonl"))
    print("done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
