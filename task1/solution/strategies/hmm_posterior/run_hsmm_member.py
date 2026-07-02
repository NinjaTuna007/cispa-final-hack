#!/usr/bin/env python3
"""Generate one HSMM member end-to-end: train-fit (tr, va) for gating/blend
weights, train+val refit -> test scores, pickle all three to
/tmp/hsmm_cache/<member>.pkl and write scores_test_hsmm_<member>.jsonl.

Members: plain (v11 emissions) | cond (cond-margin) | joint (joint-margin).
Usage: python3 run_hsmm_member.py {plain|cond|joint}
"""
import importlib.util
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs("/tmp/hsmm_cache", exist_ok=True)

member = sys.argv[1]
assert member in ("plain", "cond", "joint")

if member == "plain":
    sp = importlib.util.spec_from_file_location("hs", os.path.join(HERE, "ablate_hsmm_menu.py"))
    hs = importlib.util.module_from_spec(sp); sp.loader.exec_module(hs)
    rb, k2, hmm, cpx = hs.rb, hs.k2, hs.hmm, hs.cp
    load = k2.load_split2
    fitfn = rb.em_fit
else:
    os.environ["V15_MIXED"] = "0"
    os.environ["V15_MODE"] = member
    sp = importlib.util.spec_from_file_location("jx", os.path.join(HERE, "run_argmax2.py"))
    jx = importlib.util.module_from_spec(sp); sp.loader.exec_module(jx)
    sp2 = importlib.util.spec_from_file_location("hs", os.path.join(HERE, "ablate_hsmm_menu.py"))
    hs = importlib.util.module_from_spec(sp2); sp2.loader.exec_module(hs)
    hs.rb, hs.k2, hs.hmm = jx.rb, jx.k2, jx.hmm
    sp3 = importlib.util.spec_from_file_location("cpx", os.path.join(HERE, "ablate_countprior.py"))
    cpx = importlib.util.module_from_spec(sp3); sp3.loader.exec_module(cpx)
    cpx.rb, cpx.k2, cpx.hmm = jx.rb, jx.k2, jx.hmm
    hs.cp = cpx
    rb, k2, hmm = jx.rb, jx.k2, jx.hmm
    load = jx.load_split_joint
    fitfn = jx.fit_params_joint if hasattr(jx, "fit_params_joint") else rb.em_fit

tr_rows, tr_obs = load("train")
va_rows, va_obs = load("validation")
tr_docs = [(o, r["labels"]) for o, r in zip(tr_obs, tr_rows)]

P = fitfn(tr_docs)
lcp = np.log(cpx.count_prior(tr_docs))
ldur = np.log(hs.duration_prior(tr_docs, P))
s_tr = hs.score_hsmm(tr_obs, P, lcp, ldur)
s_va = hs.score_hsmm(va_obs, P, lcp, ldur)
t = hmm.pooled_tpr(s_tr, tr_rows)
v = hmm.pooled_tpr(s_va, va_rows)
print(f"{member}: train {t:.4f}  val {v:.4f}", flush=True)

all_docs = tr_docs + [(o, r["labels"]) for o, r in zip(va_obs, va_rows)]
P_all = fitfn(all_docs)
lcp_all = np.log(cpx.count_prior(all_docs))
ldur_all = np.log(hs.duration_prior(all_docs, P_all))
te_rows, te_obs = load("test")
s_te = hs.score_hsmm(te_obs, P_all, lcp_all, ldur_all)

with open(f"/tmp/hsmm_cache/{member}.pkl", "wb") as fh:
    pickle.dump((s_tr, s_va, s_te), fh)
hmm.write_scores(te_rows, s_te,
                 os.path.join(HERE, f"scores_test_hsmm_{member}.jsonl"))
print(f"{member}: DONE", flush=True)
