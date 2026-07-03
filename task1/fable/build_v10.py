"""v10: ensemble of two decorrelated semi-Markov decoders (mean log-odds).

  E = fine-u emissions (exp30-C) + joint argmax table, refractory G6 decode
  D = graded-dgap + fine-u emissions (exp30-D, no joint table), G0 decode

Shared-fold OOF rep1: E+D = 0.5125 vs v9 single 0.5030 (+0.0095).
"""
import json, sys, time
from pathlib import Path
import numpy as np
import warnings
warnings.filterwarnings("ignore")
from lab import load, doc_slices, tpr_at_fpr
import emp_llr, argmax_llr, kgw_llr
from exp24_semimarkov import fit_duration_trans, semimarkov_logodds
from exp28_joint import fit_joint
from exp30_graded import fit_dgap, fit_u_fine, doc_L_variant
from exp31_refractory import semimarkov_logodds_gap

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
JL = fit_joint(DOCS)
DG = fit_dgap(DOCS)
UF = fit_u_fine(DOCS)
durs, dpmf, pe, fam_p = fit_duration_trans(DOCS)
base = (Tg, Tt, tabs)

def decode(d):
    L_E = doc_L_variant(d, base, None, UF, JL)
    L_D = doc_L_variant(d, base, DG, UF, None)
    lo_E = semimarkov_logodds_gap(L_E, durs, dpmf, pe, fam_p, 1.0, 0.5, 6)
    lo_D = semimarkov_logodds(L_D, durs, dpmf, pe, fam_p, 1.0, 0.5)
    return 0.5 * (lo_E + lo_D)

y = np.concatenate([d["y"] for d in DOCS])
lo_tv = np.concatenate([decode(d) for d in DOCS])
print(f"trainval fit-on-all pooled = {tpr_at_fpr(lo_tv, y):.4f} [{time.time()-t0:.0f}s]",
      flush=True)

TDOCS = emp_llr.load_docs("test")
argmax_llr.attach_argmax(TDOCS, {d["id"]: "test" for d in TDOCS})
kgw_llr.attach_kgw_mass(TDOCS, {d["id"]: "test" for d in TDOCS})
outs = []
for k, d in enumerate(TDOCS):
    outs.append(decode(d))
    if (k + 1) % 300 == 0:
        print(f"  {k+1}/1320 [{time.time()-t0:.0f}s]", flush=True)
lo = np.concatenate(outs)
np.save(HERE / "v10_test_logodds.npy", lo)

Xte, yte, gte, _, te_ids, te_lens = load("test")
assert [d["id"] for d in TDOCS] == list(te_ids) and len(lo) == len(gte)
final = rankpct(lo)
out = HERE / "submission_fable_v10.jsonl"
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
