"""Validate the written score files against the submission contract."""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOLUTION = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, SOLUTION)
from common import data, metric  # noqa: E402


def load_jsonl(p):
    out = []
    with open(p) as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def check(split, fname):
    rows = data.load(split)
    exp_len = {r["document_id"]: len(r["token_ids"]) for r in rows}
    preds = load_jsonl(os.path.join(HERE, fname))
    seen = set()
    for p in preds:
        assert set(p.keys()) == {"document_id", "scores", "raw"}, f"bad keys {p.keys()}"
        did = p["document_id"]
        assert did in exp_len, f"unexpected id {did}"
        assert did not in seen, f"dup id {did}"
        seen.add(did)
        assert len(p["scores"]) == exp_len[did], f"{did} scores len"
        assert len(p["raw"]) == exp_len[did], f"{did} raw len"
        for v in p["scores"]:
            assert isinstance(v, (int, float)) and math.isfinite(v) and 0.0 <= v <= 1.0
        for v in p["raw"]:
            assert isinstance(v, (int, float)) and math.isfinite(v)
    missing = set(exp_len) - seen
    assert not missing, f"missing {len(missing)} docs"
    print(f"  [{split}] {fname}: {len(preds)} docs OK, all ids present, "
          f"scores in [0,1], raw finite")
    return preds


def main():
    vp = check("validation", "scores_validation.jsonl")
    check("test", "scores_test.jsonl")

    # re-derive val metric straight from the written file (independent of run.py)
    rows = {r["document_id"]: r for r in data.load("validation")}
    s, y, raw = [], [], []
    for p in vp:
        s.extend(p["scores"]); raw.extend(p["raw"]); y.extend(rows[p["document_id"]]["labels"])
    s = np.array(s); raw = np.array(raw); y = np.array(y)
    print(f"\n  val TPR@0.1%FPR from scores file  = {metric.tpr_at_fpr(s, y, 0.001):.4f}")
    print(f"  val TPR@0.1%FPR from raw   file  = {metric.tpr_at_fpr(raw, y, 0.001):.4f} (should match: monotonic)")
    print(f"  raw z: neg mean={raw[y==0].mean():.3f} p99.9={np.percentile(raw[y==0],99.9):.2f} | "
          f"pos mean={raw[y==1].mean():.3f}")
    # test raw distribution sanity
    tp = load_jsonl(os.path.join(HERE, "scores_test.jsonl"))
    traw = np.concatenate([np.array(p["raw"]) for p in tp])
    print(f"  test raw z: mean={traw.mean():.3f} p50={np.percentile(traw,50):.2f} "
          f"p99={np.percentile(traw,99):.2f} max={traw.max():.2f} frac>2.5={ (traw>2.5).mean():.3f}")


if __name__ == "__main__":
    main()
