#!/usr/bin/env python3
"""HSMM member over M3 emissions (cond-margin + 'mixed' 6th state)."""
import importlib.util, os, pickle
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["V15_MIXED"] = "1"
os.environ["V15_MODE"] = "cond"
sp = importlib.util.spec_from_file_location("jx", os.path.join(HERE, "run_argmax2.py"))
jx = importlib.util.module_from_spec(sp); sp.loader.exec_module(jx)
sp2 = importlib.util.spec_from_file_location("hs", os.path.join(HERE, "ablate_hsmm_menu.py"))
hs = importlib.util.module_from_spec(sp2); sp2.loader.exec_module(hs)
hs.rb, hs.k2, hs.hmm = jx.rb, jx.k2, jx.hmm
sp3 = importlib.util.spec_from_file_location("cpx", os.path.join(HERE, "ablate_countprior.py"))
cpx = importlib.util.module_from_spec(sp3); sp3.loader.exec_module(cpx)
cpx.rb, cpx.k2, cpx.hmm = jx.rb, jx.k2, jx.hmm
hs.cp = cpx
# NFAM grows to 5 with the mixed state; HSMM code uses hmm.NF - 1 via hs module
hs.NFAM = jx.hmm.NF - 1

load = jx.load_split_joint
fitfn = jx.fit_params_joint if hasattr(jx, "fit_params_joint") else jx.rb.em_fit
tr_rows, tr_obs = load("train")
va_rows, va_obs = load("validation")
tr_docs = [(o, r["labels"]) for o, r in zip(tr_obs, tr_rows)]
P = fitfn(tr_docs)
lcp = np.log(cpx.count_prior(tr_docs))
ldur = np.log(hs.duration_prior(tr_docs, P))
s_tr = hs.score_hsmm(tr_obs, P, lcp, ldur)
s_va = hs.score_hsmm(va_obs, P, lcp, ldur)
print(f"hsmm_m3: train {jx.hmm.pooled_tpr(s_tr, tr_rows):.4f} val {jx.hmm.pooled_tpr(s_va, va_rows):.4f}", flush=True)
all_docs = tr_docs + [(o, r["labels"]) for o, r in zip(va_obs, va_rows)]
P_all = fitfn(all_docs)
lcp_all = np.log(cpx.count_prior(all_docs))
ldur_all = np.log(hs.duration_prior(all_docs, P_all))
te_rows, te_obs = load("test")
s_te = hs.score_hsmm(te_obs, P_all, lcp_all, ldur_all)
with open("/tmp/hsmm_cache/m3.pkl", "wb") as fh:
    pickle.dump((s_tr, s_va, s_te), fh)
print("hsmm_m3: DONE", flush=True)
