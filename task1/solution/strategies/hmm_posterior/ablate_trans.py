#!/usr/bin/env python3
"""Ablation: scale the ML-fit transition rates (handoff item 4), on v5.

a (clean->family entry rate) and b (family->clean exit rate) are ML point
fits from labeled span counts/lengths. Sweep multiplicative factors on each;
EM span absorption keeps the ML fits internally (only scoring transitions
are scaled). Gate: BOTH splits above v5 (0.3023 / 0.3808).
"""
import importlib.util
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

BASE_TRAIN = 0.3023
BASE_VAL = 0.3808
FACTORS = [0.5, 1.0, 2.0]

spec = importlib.util.spec_from_file_location(
    "ablate_kgw2d", os.path.join(HERE, "ablate_kgw2d.py"))
k2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(k2)
hmm = k2.hmm


def scaled(P, fa, fb):
    Q = dict(P)
    Q["a"] = {k: min(v * fa, 0.02) for k, v in P["a"].items()}
    Q["b"] = {k: min(v * fb, 0.5) for k, v in P["b"].items()}
    return Q


def main():
    print("=== transition sweep on v5: a*fa (entry), b*fb (exit) ===")
    tr_rows, tr_obs = k2.load_split2("train")
    va_rows, va_obs = k2.load_split2("validation")
    P_tr = hmm.fit_params_em([(o, r["labels"]) for o, r in zip(tr_obs, tr_rows)])

    best = None
    for fa in FACTORS:
        for fb in FACTORS:
            Q = scaled(P_tr, fa, fb)
            t = hmm.pooled_tpr(hmm.score_docs(tr_obs, Q), tr_rows)
            v = hmm.pooled_tpr(hmm.score_docs(va_obs, Q), va_rows)
            gate = t > BASE_TRAIN and v > BASE_VAL
            base = fa == 1.0 and fb == 1.0
            print(f"  fa={fa:<4} fb={fb:<4} train {t:.4f} ({t-BASE_TRAIN:+.4f})  "
                  f"val {v:.4f} ({v-BASE_VAL:+.4f})"
                  f"  {'(v5 baseline)' if base else ('GATE PASS' if gate else '')}")
            if gate and not base and (best is None or t + v > best[2] + best[3]):
                best = (fa, fb, t, v)

    if best is None:
        print("  no factor pair passes the gate -> no test scores written")
        return
    fa, fb = best[0], best[1]
    print(f"  -> writing test scores with fa={fa} fb={fb}")
    P_all = hmm.fit_params_em([(o, r["labels"]) for o, r in
                               zip(tr_obs + va_obs,
                                   list(tr_rows) + list(va_rows))])
    Q_all = scaled(P_all, fa, fb)
    te_rows, te_obs = k2.load_split2("test")
    s_te = hmm.score_docs(te_obs, Q_all)
    out = os.path.join(HERE, "scores_test_trans.jsonl")
    hmm.write_scores(te_rows, s_te, out)


if __name__ == "__main__":
    main()
