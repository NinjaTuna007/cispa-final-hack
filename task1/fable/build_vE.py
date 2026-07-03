"""E-only test decode: fine-u emissions + joint argmax table, G6 refractory.
Stable single model (OOF 0.5027-0.5047 vs A 0.5017); for blending with yolo
blend8 (replaces v9 as my blend member)."""
import time
from pathlib import Path
import numpy as np
import warnings
warnings.filterwarnings("ignore")
from lab import load, tpr_at_fpr
import emp_llr, argmax_llr, kgw_llr
from exp24_semimarkov import fit_duration_trans
from exp28_joint import fit_joint
from exp30_graded import fit_u_fine, doc_L_variant
from exp31_refractory import semimarkov_logodds_gap

HERE = Path(__file__).resolve().parent
t0 = time.time()
DOCS = emp_llr.load_docs("train") + emp_llr.load_docs("validation")
split_of = {d["id"]: ("train" if d["id"].startswith("train") else "validation")
            for d in DOCS}
argmax_llr.attach_argmax(DOCS, split_of)
kgw_llr.attach_kgw_mass(DOCS, split_of)
Tg, Tt, _ = emp_llr.fit_tables(DOCS)
tabs = argmax_llr.fit_match_tables(DOCS)
JL = fit_joint(DOCS)
UF = fit_u_fine(DOCS)
durs, dpmf, pe, fam_p = fit_duration_trans(DOCS)
base = (Tg, Tt, tabs)

y = np.concatenate([d["y"] for d in DOCS])
lo_tv = np.concatenate([semimarkov_logodds_gap(
    doc_L_variant(d, base, None, UF, JL), durs, dpmf, pe, fam_p, 1.0, 0.5, 6)
    for d in DOCS])
print(f"fit-on-all pooled = {tpr_at_fpr(lo_tv, y):.4f} [{time.time()-t0:.0f}s]",
      flush=True)

TDOCS = emp_llr.load_docs("test")
argmax_llr.attach_argmax(TDOCS, {d["id"]: "test" for d in TDOCS})
kgw_llr.attach_kgw_mass(TDOCS, {d["id"]: "test" for d in TDOCS})
outs = []
for k, d in enumerate(TDOCS):
    outs.append(semimarkov_logodds_gap(
        doc_L_variant(d, base, None, UF, JL), durs, dpmf, pe, fam_p, 1.0, 0.5, 6))
    if (k + 1) % 300 == 0:
        print(f"  {k+1}/1320 [{time.time()-t0:.0f}s]", flush=True)
np.save(HERE / "vE_test_logodds.npy", np.concatenate(outs))
print("saved vE_test_logodds.npy", flush=True)
