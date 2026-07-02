#!/usr/bin/env python3
"""Ablation: HMM(v5) log-odds + c * multiscale window z (handoff item 3).

The window z (strategies/textseal_gumbel_entropy/run_multiscale.py) has NO
fitted parameters (fixed thetas, doc-normalized entropy weights), so blending
it is safe against val overfit; the only tuned knob is the single scalar c.
Earlier rank-blend vs HMM v1 was split-inconsistent — this is the additive
form on v5, per the handoff. Gate: BOTH splits above v5 (0.3023 / 0.3808).
"""
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOLUTION_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))
TSE_DIR = os.path.join(SOLUTION_DIR, "strategies", "textseal_gumbel_entropy")
sys.path.insert(0, SOLUTION_DIR)

BASE_TRAIN = 0.3023
BASE_VAL = 0.3808
C_GRID = [0.05, 0.1, 0.2, 0.3, 0.5]

# v5 = run.py + 2D kgw patches from ablate_kgw2d (applied at import)
spec = importlib.util.spec_from_file_location(
    "ablate_kgw2d", os.path.join(HERE, "ablate_kgw2d.py"))
k2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(k2)
hmm = k2.hmm

sys.path.insert(0, TSE_DIR)
mspec = importlib.util.spec_from_file_location(
    "run_multiscale", os.path.join(TSE_DIR, "run_multiscale.py"))
ms = importlib.util.module_from_spec(mspec)
mspec.loader.exec_module(ms)

from common import entropy  # noqa: E402


def window_z_split(split, rows):
    H = entropy.load_entropy(split, ms.MODEL)
    det = ms.make_detector(H)
    return [ms.multiscale_combined_z(det, r["token_ids"], r["document_id"])
            for r in rows]


def main():
    print("=== HMM v5 logodds + c * multiscale window z ===")
    tr_rows, tr_obs = k2.load_split2("train")
    va_rows, va_obs = k2.load_split2("validation")

    P_tr = hmm.fit_params_em([(o, r["labels"]) for o, r in zip(tr_obs, tr_rows)])
    lo_tr = hmm.score_docs(tr_obs, P_tr)
    lo_va = hmm.score_docs(va_obs, P_tr)
    z_tr = window_z_split("train", tr_rows)
    z_va = window_z_split("validation", va_rows)

    best = None
    for c in C_GRID:
        s_tr = [lo + c * z for lo, z in zip(lo_tr, z_tr)]
        s_va = [lo + c * z for lo, z in zip(lo_va, z_va)]
        t = hmm.pooled_tpr(s_tr, tr_rows)
        v = hmm.pooled_tpr(s_va, va_rows)
        gate = t > BASE_TRAIN and v > BASE_VAL
        print(f"  c={c:<5} train {t:.4f} ({t-BASE_TRAIN:+.4f})  "
              f"val {v:.4f} ({v-BASE_VAL:+.4f})  {'GATE PASS' if gate else ''}")
        if gate and (best is None or t + v > best[1] + best[2]):
            best = (c, t, v)

    if best is None:
        print("  no c passes the gate -> no test scores written")
        return
    c = best[0]
    print(f"  -> writing test scores with c={c}")
    P_all = hmm.fit_params_em([(o, r["labels"]) for o, r in
                               zip(tr_obs + va_obs,
                                   list(tr_rows) + list(va_rows))])
    te_rows, te_obs = k2.load_split2("test")
    lo_te = hmm.score_docs(te_obs, P_all)
    z_te = window_z_split("test", te_rows)
    s_te = [lo + c * z for lo, z in zip(lo_te, z_te)]
    out = os.path.join(HERE, "scores_test_blend.jsonl")
    hmm.write_scores(te_rows, s_te, out)


if __name__ == "__main__":
    main()
