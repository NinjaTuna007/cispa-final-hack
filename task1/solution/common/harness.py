"""Shared evaluation + submission-building harness for task1.

A *strategy* is any callable `score_doc(row) -> list[float]` returning one
confidence in [0,1] per token (len == len(row['token_ids'])). Use `evaluate`
to score a strategy on the labeled validation split with the official metric,
and `build_submission` to turn it into a submission .jsonl over the test split.

Import from a strategy script with:
    import sys; sys.path.insert(0, "<abs path to task1/solution>")
    from common import data, metric, harness
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

from . import data, metric

ScoreDoc = Callable[[dict[str, Any]], list]

TASK_DIR = data.TASK_DIR
SOLUTION_DIR = TASK_DIR / "solution"


def evaluate(score_doc: ScoreDoc, split: str = "validation",
             target_fpr: float = 0.001, verbose: bool = True) -> float:
    """Run a strategy on a labeled split, return pooled TPR@FPR.

    Also prints a small diagnostic. Enforces the length contract loudly so a
    broken strategy fails here (locally) rather than at submission time.
    """
    rows = data.load(split)
    pooled_scores: list[float] = []
    pooled_labels: list[int] = []
    for r in rows:
        sc = list(score_doc(r))
        n = len(r["token_ids"])
        if len(sc) != n:
            raise ValueError(f"{r['document_id']}: got {len(sc)} scores, need {n}")
        for v in sc:
            fv = float(v)
            if not math.isfinite(fv) or not 0.0 <= fv <= 1.0:
                raise ValueError(f"{r['document_id']}: score {fv} outside [0,1]/finite")
        pooled_scores.extend(sc)
        pooled_labels.extend(r["labels"])
    tpr = metric.tpr_at_fpr(pooled_scores, pooled_labels, target_fpr)
    if verbose:
        pos = sum(pooled_labels)
        print(f"[{split}] TPR@{target_fpr*100:.1f}%FPR = {tpr:.4f}  "
              f"({len(rows)} docs, {len(pooled_labels)} tokens, "
              f"{pos} watermarked = {pos/len(pooled_labels):.1%})")
    return tpr


def build_submission(score_doc: ScoreDoc, out_path: str | Path,
                     split: str = "test") -> Path:
    """Score the test split and write a valid submission .jsonl.

    Enforces the hard submission rules (one row/doc, exact length, finite [0,1])
    so we never waste a leaderboard cooldown on a malformed file.
    """
    rows = data.load(split)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    n_tokens = 0
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in rows:
            sc = [float(v) for v in score_doc(r)]
            if len(sc) != len(r["token_ids"]):
                raise ValueError(f"{r['document_id']}: length mismatch")
            for v in sc:
                if not math.isfinite(v) or not 0.0 <= v <= 1.0:
                    raise ValueError(f"{r['document_id']}: bad score {v}")
            fh.write(json.dumps({"document_id": r["document_id"], "scores": sc},
                                separators=(",", ":")))
            fh.write("\n")
            n_tokens += len(sc)
    tmp.replace(out_path)
    print(f"wrote {out_path}  ({len(rows)} docs, {n_tokens} scores)")
    return out_path


def sweep_threshold_report(score_doc: ScoreDoc, split: str = "validation") -> None:
    """Diagnostic: TPR at several FPRs, to see the score's separation profile."""
    rows = data.load(split)
    s, y = [], []
    for r in rows:
        s.extend(score_doc(r))
        y.extend(r["labels"])
    for fpr in (0.0005, 0.001, 0.005, 0.01, 0.05):
        print(f"  TPR@{fpr*100:.2f}%FPR = {metric.tpr_at_fpr(s, y, fpr):.4f}")
