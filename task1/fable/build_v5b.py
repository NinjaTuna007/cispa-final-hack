"""v5: rank-blend of the v4 lgbm test scores (already smooth4) with the TCN
test scores (smooth4 applied here), w(TCN)=0.5. CV: 0.3406 ± 0.013 @0.1%."""
import json, sys
from pathlib import Path
import numpy as np
from lab import load, smooth_doc, doc_slices

HERE = Path(__file__).resolve().parent
W = 0.7

def rankpct(x):
    o = np.argsort(np.argsort(x, kind="mergesort"), kind="mergesort")
    return o / max(1, len(x) - 1)

Xte, yte, gte, _, te_ids, te_lens = load("test")
lg = np.load(HERE / "v4_test_scores.npy")           # lgbm bag5 + smooth4
tc = smooth_doc(np.load(HERE / "tcn_test_scores.npy"), gte, 4)
assert len(lg) == len(tc) == len(gte)
final = np.clip((1 - W) * rankpct(lg) + W * rankpct(tc), 0.0, 1.0)

out = HERE / "submission_fable_v5b.jsonl"
with open(out, "w") as fh:
    for (lo, hi), did, ln in zip(doc_slices(gte), te_ids, te_lens):
        assert hi - lo == ln
        fh.write(json.dumps({"document_id": did,
                             "scores": [round(float(v), 6) for v in final[lo:hi]]}) + "\n")
print(f"wrote {out} ({out.stat().st_size/1e6:.1f}MB)")

sys.path.insert(0, str(HERE.parent / "dataset"))
from task_template import validate_predictions  # type: ignore
rows = [json.loads(l) for l in open(out)]
test_rows = [json.loads(l) for l in open(HERE.parent / "dataset" / "test.jsonl")]
validate_predictions(rows, test_rows)
print("validate_predictions: PASS")
