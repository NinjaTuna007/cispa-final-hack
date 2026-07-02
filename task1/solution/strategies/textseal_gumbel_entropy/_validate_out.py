#!/usr/bin/env python3
"""Independently re-check the written score files against the submission
contract and re-derive the validation metric straight from disk.

Contract: exactly one row per doc (matching split doc_ids & order-independent),
len(scores)==len(token_ids), every score finite in [0,1]; `raw` present with the
same length. Re-derives TPR@0.1%FPR from the file's `scores` and from `raw`
(must match run.py). GPU-free."""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOLUTION_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, SOLUTION_DIR)
from common import data, metric  # noqa: E402


def load_jsonl(path):
    out = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                o = json.loads(line)
                out[o["document_id"]] = o
    return out


def check(split, path):
    rows = data.load(split)
    got = load_jsonl(path)
    assert len(got) == len(rows), f"{split}: {len(got)} rows != {len(rows)} docs"
    ids = {r["document_id"] for r in rows}
    assert set(got) == ids, f"{split}: doc_id set mismatch"
    n_tok = 0
    for r in rows:
        o = got[r["document_id"]]
        n = len(r["token_ids"])
        sc = o["scores"]
        assert len(sc) == n, f"{r['document_id']}: {len(sc)} scores != {n}"
        assert "raw" in o and len(o["raw"]) == n, f"{r['document_id']}: raw len"
        for v in sc:
            fv = float(v)
            assert math.isfinite(fv) and 0.0 <= fv <= 1.0, f"{r['document_id']}: {fv}"
        n_tok += n
    print(f"[{split}] OK: {len(rows)} docs, {n_tok} tokens, contract satisfied")

    if "labels" in rows[0]:
        s, sraw, y = [], [], []
        for r in rows:
            o = got[r["document_id"]]
            s.extend(o["scores"]); sraw.extend(o["raw"]); y.extend(r["labels"])
        tpr_s = metric.tpr_at_fpr(s, y, 0.001)
        tpr_r = metric.tpr_at_fpr(sraw, y, 0.001)
        print(f"[{split}] TPR@0.1%FPR from scores = {tpr_s:.4f}, "
              f"from raw = {tpr_r:.4f}  (should match; baseline 0.2336)")


def main():
    check("validation", os.path.join(HERE, "scores_validation.jsonl"))
    test_path = os.path.join(HERE, "scores_test.jsonl")
    if os.path.exists(test_path):
        check("test", test_path)
    else:
        print("[test] scores_test.jsonl not present yet")


if __name__ == "__main__":
    main()
