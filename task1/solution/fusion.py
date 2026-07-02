"""Fuse per-family detector signals into one per-token watermark probability.

Consumes each strategy's `strategies/<name>/scores_<split>.jsonl` (contract:
one JSON/doc with `document_id`, `scores` [0,1], `raw` float — same length as
token_ids). Since a token is watermarked if *any* family was active, `max` over
the calibrated per-family scores is a strong prior; we also fit a supervised
meta-model (logistic regression on pooled TRAIN tokens over the family
features) and compare everything on VALIDATION with the official metric.

Run:  python fusion.py            # evaluate all fusions on validation
      python fusion.py --submit   # build submission.jsonl from the best method
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import data, harness, metric  # noqa: E402

STRAT_DIR = Path(__file__).resolve().parent / "strategies"


def discover(split: str) -> dict[str, dict[str, dict]]:
    """Return {strategy_name: {document_id: record}} for whatever is available."""
    found: dict[str, dict[str, dict]] = {}
    if not STRAT_DIR.exists():
        return found
    for d in sorted(STRAT_DIR.iterdir()):
        f = d / f"scores_{split}.jsonl"
        if f.is_file():
            rows: dict[str, dict] = {}
            with open(f, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        r = json.loads(line)
                        rows[r["document_id"]] = r
            if rows:
                found[d.name] = rows
    return found


def stack(split: str, channel: str = "scores"):
    """Build a pooled (tokens x n_strategies) feature matrix aligned to labels.

    Missing docs/strategies are filled with 0.0 so shapes always line up.
    Returns (names, X, y_or_None, rows).
    """
    rows = data.load(split)
    strat = discover(split)
    names = sorted(strat.keys())
    feats: dict[str, list[float]] = {n: [] for n in names}
    labels: list[int] = []
    for r in rows:
        did, n = r["document_id"], len(r["token_ids"])
        for nm in names:
            rec = strat[nm].get(did)
            vals = rec.get(channel) if rec else None
            if not (isinstance(vals, list) and len(vals) == n):
                vals = [0.0] * n
            feats[nm].extend(float(v) for v in vals)
        if "labels" in r:
            labels.extend(r["labels"])
    X = np.array([feats[n] for n in names], dtype=float).T if names else np.zeros((0, 0))
    y = np.array(labels, dtype=int) if labels else None
    return names, X, y, rows


def _logreg_fit(X, y, epochs=500, lr=0.5, l2=1e-4):
    """Tiny standardized logistic regression (numpy) — no sklearn dependency."""
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = (X - mu) / sd
    Xs = np.c_[Xs, np.ones(len(Xs))]
    w = np.zeros(Xs.shape[1])
    for _ in range(epochs):
        p = 1 / (1 + np.exp(-(Xs @ w)))
        g = Xs.T @ (p - y) / len(y) + l2 * w
        w -= lr * g
    return (mu, sd, w)


def _logreg_pred(model, X):
    mu, sd, w = model
    Xs = np.c_[(X - mu) / sd, np.ones(len(X))]
    return 1 / (1 + np.exp(-(Xs @ w)))


def evaluate(target_fpr: float = 0.001):
    """Print validation TPR@FPR for each individual strategy and each fusion."""
    names, Xv, yv, _ = stack("validation", "scores")
    if not names:
        print("No strategy outputs found yet under", STRAT_DIR)
        print("(strategies still running — re-run once scores_validation.jsonl exist.)")
        return {}
    print(f"strategies available: {names}\n")
    results: dict[str, float] = {}

    for i, nm in enumerate(names):
        results[nm] = metric.tpr_at_fpr(Xv[:, i], yv, target_fpr)
    results["fuse:max"] = metric.tpr_at_fpr(Xv.max(1), yv, target_fpr)
    results["fuse:mean"] = metric.tpr_at_fpr(Xv.mean(1), yv, target_fpr)

    # Supervised meta-model trained on TRAIN (scores channel; add raw if present).
    _, Xtr_s, ytr, _ = stack("train", "scores")
    if ytr is not None and len(Xtr_s):
        model = _logreg_fit(Xtr_s, ytr)
        results["fuse:logreg(scores)"] = metric.tpr_at_fpr(_logreg_pred(model, Xv), yv, target_fpr)
        # scores + raw channel, if strategies provided raw
        nr, Xtr_r, _, _ = stack("train", "raw")
        _, Xv_r, _, _ = stack("validation", "raw")
        if nr and Xtr_r.shape == Xtr_s.shape:
            Xtr2 = np.c_[Xtr_s, Xtr_r]
            Xv2 = np.c_[Xv, Xv_r]
            model2 = _logreg_fit(Xtr2, ytr)
            results["fuse:logreg(scores+raw)"] = metric.tpr_at_fpr(_logreg_pred(model2, Xv2), yv, target_fpr)

    print("Validation TPR@%.1f%%FPR:" % (target_fpr * 100))
    for k, v in sorted(results.items(), key=lambda kv: -kv[1]):
        print(f"  {v:.4f}  {k}")
    return results


def build_submission(method: str = "max", out="submission.jsonl"):
    """Build a test submission using the chosen fusion method."""
    names, Xte, _, rows = stack("test", "scores")
    if not names:
        raise SystemExit("No strategy test outputs found yet.")
    if method == "max":
        pooled = Xte.max(1)
    elif method == "mean":
        pooled = Xte.mean(1)
    elif method.startswith("logreg"):
        _, Xtr, ytr, _ = stack("train", "scores")
        model = _logreg_fit(Xtr, ytr)
        pooled = _logreg_pred(model, Xte)
    else:
        raise ValueError(method)
    # unflatten pooled vector back to per-doc lists in dataset order
    out_path = Path(__file__).resolve().parent / out
    idx = 0
    with open(out_path, "w", encoding="utf-8") as fh:
        for r in rows:
            n = len(r["token_ids"])
            sc = np.clip(pooled[idx:idx + n], 0.0, 1.0).tolist()
            idx += n
            fh.write(json.dumps({"document_id": r["document_id"], "scores": sc},
                                separators=(",", ":")) + "\n")
    print(f"wrote {out_path} using method={method}")
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--submit", action="store_true", help="build submission.jsonl")
    ap.add_argument("--method", default="max")
    args = ap.parse_args()
    if args.submit:
        build_submission(args.method)
    else:
        evaluate()
