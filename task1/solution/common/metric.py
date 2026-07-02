"""The official task-1 metric: TPR @ 0.1% FPR, pooled over all tokens.

The competition pools every token from every document in a leaderboard subset,
then computes the true-positive rate at the threshold where the false-positive
rate is 0.1%. A token is "predicted positive" if its score >= threshold; the
metric is the best TPR achievable at FPR <= target_fpr. This matches the point
sklearn's roc_curve would report, implemented in pure numpy so no strategy
needs sklearn.
"""
from __future__ import annotations

import numpy as np


def tpr_at_fpr(scores, labels, target_fpr: float = 0.001) -> float:
    """Best TPR at FPR <= target_fpr over pooled (scores, labels).

    scores: iterable of floats in [0,1]; labels: iterable of {0,1}.
    Returns TPR in [0,1], or nan if a class is absent.
    """
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    P = int((y == 1).sum())
    N = int((y == 0).sum())
    if P == 0 or N == 0:
        return float("nan")

    order = np.argsort(-s, kind="mergesort")  # descending, stable
    s = s[order]
    y = y[order]
    tp = np.cumsum(y == 1)
    fp = np.cumsum(y == 0)

    # Evaluate only at distinct score values (threshold = that score, >=). The
    # last index of each tie-group holds the full count of tokens with score>=v.
    last_of_group = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    tpr = tp[last_of_group] / P
    fpr = fp[last_of_group] / N

    ok = fpr <= target_fpr
    return float(tpr[ok].max()) if ok.any() else 0.0


def tpr_at_fpr_pooled(per_doc_scores, per_doc_labels, target_fpr: float = 0.001) -> float:
    """Same metric, but takes per-document lists and pools them first."""
    flat_s: list[float] = []
    flat_y: list[int] = []
    for sc, lb in zip(per_doc_scores, per_doc_labels):
        flat_s.extend(sc)
        flat_y.extend(lb)
    return tpr_at_fpr(flat_s, flat_y, target_fpr)
