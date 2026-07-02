#!/usr/bin/env python3
"""Ablation: number of p_obs quantile bins for the HMM emissions.

v4 baseline (N_PBINS=4): train 0.3015, val 0.3718. Gate for producing test
scores: BOTH splits must improve. Usage: python3 ablate_pbins.py 8
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

BASE_TRAIN = 0.3015
BASE_VAL = 0.3718


def load_hmm():
    spec = importlib.util.spec_from_file_location("hmm", os.path.join(HERE, "run.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    n_pbins = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    hmm = load_hmm()
    hmm.N_PBINS = n_pbins
    hmm.NB_H = n_pbins
    hmm._P_EDGES = None  # force re-derivation of quantile edges

    print(f"=== N_PBINS={n_pbins} (baseline 4: train {BASE_TRAIN} val {BASE_VAL}) ===")
    tr_rows, tr_obs = hmm.load_split("train")
    va_rows, va_obs = hmm.load_split("validation")

    P_tr = hmm.fit_params_em([(o, r["labels"]) for o, r in zip(tr_obs, tr_rows)])
    print("  kgw q1 per p-bin:", [round(float(x), 3) for x in P_tr["q1_kgw"]])
    s_tr = hmm.score_docs(tr_obs, P_tr)
    s_va = hmm.score_docs(va_obs, P_tr)
    tpr_tr = hmm.pooled_tpr(s_tr, tr_rows)
    tpr_va = hmm.pooled_tpr(s_va, va_rows)
    d_tr, d_va = tpr_tr - BASE_TRAIN, tpr_va - BASE_VAL
    print(f"  train {tpr_tr:.4f} ({d_tr:+.4f})   val {tpr_va:.4f} ({d_va:+.4f})")

    if tpr_tr > BASE_TRAIN and tpr_va > BASE_VAL:
        print("  BOTH SPLITS UP -> refitting train+val, writing test scores")
        P_all = hmm.fit_params_em([(o, r["labels"]) for o, r in
                                   zip(tr_obs + va_obs, list(tr_rows) + list(va_rows))])
        te_rows, te_obs = hmm.load_split("test")
        s_te = hmm.score_docs(te_obs, P_all)
        out = os.path.join(HERE, f"scores_test_pbins{n_pbins}.jsonl")
        hmm.write_scores(te_rows, s_te, out)
    else:
        print("  gate NOT passed -> no test scores written")


if __name__ == "__main__":
    main()
