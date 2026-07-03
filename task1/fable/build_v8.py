"""v8: explicit-duration semi-Markov decode on test (quantized span-length
prior). OOF 0.4946 ± 0.0021 (2 reps). Tables/durations fit on all 180."""
import json, sys, time
from pathlib import Path
import numpy as np
import warnings
warnings.filterwarnings("ignore")
from lab import load, doc_slices, tpr_at_fpr
import emp_llr, argmax_llr, kgw_llr
from exp22_hmm2 import doc_state_llrs
from exp24_semimarkov import fit_duration_trans, semimarkov_logodds

HERE = Path(__file__).resolve().parent

def rankpct(x):
    o = np.argsort(np.argsort(x, kind="mergesort"), kind="mergesort")
    return o / max(1, len(x) - 1)

t0 = time.time()
DOCS = emp_llr.load_docs("train") + emp_llr.load_docs("validation")
split_of = {d["id"]: ("train" if d["id"].startswith("train") else "validation")
            for d in DOCS}
argmax_llr.attach_argmax(DOCS, split_of)
kgw_llr.attach_kgw_mass(DOCS, split_of)
Tg, Tt, _ = emp_llr.fit_tables(DOCS)
tabs = argmax_llr.fit_match_tables(DOCS)
durs, dpmf, pe, fam_p = fit_duration_trans(DOCS)
print(f"durs={durs[:20]}... pe={pe:.4f} fam_p={np.round(fam_p,3)}", flush=True)

y = np.concatenate([d["y"] for d in DOCS])
lo_tv = np.concatenate([semimarkov_logodds(doc_state_llrs(d, Tg, Tt, tabs),
                                           durs, dpmf, pe, fam_p, 1.0, 0.5)
                        for d in DOCS])
print(f"trainval fit-on-all pooled = {tpr_at_fpr(lo_tv, y):.4f} [{time.time()-t0:.0f}s]",
      flush=True)

TDOCS = emp_llr.load_docs("test")
argmax_llr.attach_argmax(TDOCS, {d["id"]: "test" for d in TDOCS})
kgw_llr.attach_kgw_mass(TDOCS, {d["id"]: "test" for d in TDOCS})
outs = []
for k, d in enumerate(TDOCS):
    L = doc_state_llrs(d, Tg, Tt, tabs)
    outs.append(semimarkov_logodds(L, durs, dpmf, pe, fam_p, 1.0, 0.5))
    if (k + 1) % 200 == 0:
        print(f"  {k+1}/1320 [{time.time()-t0:.0f}s]", flush=True)
lo = np.concatenate(outs)
np.save(HERE / "v8_test_logodds.npy", lo)

Xte, yte, gte, _, te_ids, te_lens = load("test")
assert [d["id"] for d in TDOCS] == list(te_ids) and len(lo) == len(gte)
final = rankpct(lo)
out = HERE / "submission_fable_v8.jsonl"
with open(out, "w") as fh:
    for (lo_, hi), did, ln in zip(doc_slices(gte), te_ids, te_lens):
        assert hi - lo_ == ln
        fh.write(json.dumps({"document_id": did,
                             "scores": [round(float(v), 6) for v in final[lo_:hi]]}) + "\n")
print(f"wrote {out}", flush=True)

sys.path.insert(0, str(HERE.parent / "dataset"))
from task_template import validate_predictions  # type: ignore
rows = [json.loads(l) for l in open(out)]
test_rows = [json.loads(l) for l in open(HERE.parent / "dataset" / "test.jsonl")]
validate_predictions(rows, test_rows)
print("validate_predictions: PASS", flush=True)
