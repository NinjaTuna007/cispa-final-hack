"""v6: pure HMM log-odds decode on test. Tables (emp u|p, argmax-match, exact
KGW/Uni via S_g/S_u) + transitions fitted on all 180 labeled docs.
OOF (grouped, 3 reps): 0.4292 ± 0.0014 @0.1%FPR.
"""
import json, sys
from pathlib import Path
import numpy as np
import warnings
warnings.filterwarnings("ignore")
from lab import load, smooth_doc, doc_slices, tpr_at_fpr
import emp_llr, argmax_llr, kgw_llr
from exp22_hmm2 import doc_state_llrs, fit_trans
from exp23_hmmtune import logodds_doc2

HERE = Path(__file__).resolve().parent

def rankpct(x):
    o = np.argsort(np.argsort(x, kind="mergesort"), kind="mergesort")
    return o / max(1, len(x) - 1)

print("fitting on all 180 labeled docs...", flush=True)
DOCS = emp_llr.load_docs("train") + emp_llr.load_docs("validation")
split_of = {d["id"]: ("train" if d["id"].startswith("train") else "validation")
            for d in DOCS}
argmax_llr.attach_argmax(DOCS, split_of)
kgw_llr.attach_kgw_mass(DOCS, split_of)
Tg, Tt, _ = emp_llr.fit_tables(DOCS)
tabs = argmax_llr.fit_match_tables(DOCS)
trans = fit_trans(DOCS)
print(f"trans: {trans}", flush=True)

# in-sample sanity (optimistic but should be ~0.43+)
y = np.concatenate([d["y"] for d in DOCS])
lo_tv = np.concatenate([logodds_doc2(doc_state_llrs(d, Tg, Tt, tabs), trans, 1.0, 0.5, 1.0) for d in DOCS])
print(f"trainval (tables fit-on-all) pooled TPR@0.1% = {tpr_at_fpr(lo_tv, y):.4f}",
      flush=True)

print("scoring test...", flush=True)
TDOCS = emp_llr.load_docs("test")
argmax_llr.attach_argmax(TDOCS, {d["id"]: "test" for d in TDOCS})
kgw_llr.attach_kgw_mass(TDOCS, {d["id"]: "test" for d in TDOCS})
lo = np.concatenate([logodds_doc2(doc_state_llrs(d, Tg, Tt, tabs), trans, 1.0, 0.5, 1.0) for d in TDOCS])
np.save(HERE / "v7_test_logodds.npy", lo)

Xte, yte, gte, _, te_ids, te_lens = load("test")
assert [d["id"] for d in TDOCS] == list(te_ids)
assert len(lo) == len(gte)
final = rankpct(lo)

out = HERE / "submission_fable_v7.jsonl"
with open(out, "w") as fh:
    for (lo_, hi), did, ln in zip(doc_slices(gte), te_ids, te_lens):
        assert hi - lo_ == ln
        fh.write(json.dumps({"document_id": did,
                             "scores": [round(float(v), 6) for v in final[lo_:hi]]}) + "\n")
print(f"wrote {out} ({out.stat().st_size/1e6:.1f}MB)", flush=True)

sys.path.insert(0, str(HERE.parent / "dataset"))
from task_template import validate_predictions  # type: ignore
rows = [json.loads(l) for l in open(out)]
test_rows = [json.loads(l) for l in open(HERE.parent / "dataset" / "test.jsonl")]
validate_predictions(rows, test_rows)
print("validate_predictions: PASS", flush=True)
