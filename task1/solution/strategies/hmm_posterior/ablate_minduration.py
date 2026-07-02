#!/usr/bin/env python3
"""v15 candidate: hard minimum span duration via phase chains.

Span lengths are >= 24 always (canonical grid {31,47,63,95,159,320}), but
the geometric duration prior (even at fb=3) puts ~45% of its mass on d<24.
Each family gets M mandatory phases (deterministic advance, emissions apply
each step) followed by one geometric tail phase, i.e. min duration M+1 with
a geometric tail — a standard phase-type duration. States: 1 + 4*(M+1).

The full HSMM attempt (ablate_hsmm.py) cratered; this is the minimal
structural fix with none of the segment-marginalization machinery.

Gate: BOTH train > 0.3926 and val > 0.4426 (v11 flat baseline; count/
ensemble wrappers stack after if this lands).
"""
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

BASE_TRAIN, BASE_VAL = 0.3926, 0.4426
M = 20                       # mandatory phases -> min duration M+1

spec = importlib.util.spec_from_file_location("rb", os.path.join(HERE, "run_best.py"))
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)
k2, hmm = rb.k2, rb.hmm

NFAM = hmm.NF - 1
NS = 1 + NFAM * (M + 1)


def s_phase(f, m):
    """family f (0..3), phase m (0..M; M = geometric tail)."""
    return 1 + f * (M + 1) + m


def build_logA(P):
    a = {f: min(v * rb.FA, 0.02) for f, v in P["a"].items()}
    b = {f: min(v * rb.FB, 0.5) for f, v in P["b"].items()}
    A = np.zeros((NS, NS))
    fams = hmm.STATES[1:]
    A[0, 0] = 1.0 - sum(a.values())
    for fi, f in enumerate(fams):
        A[0, s_phase(fi, 0)] = a[f]
        for m in range(M):
            A[s_phase(fi, m), s_phase(fi, m + 1)] = 1.0
        # geometric tail with rate adjusted so the MEAN matches the ML fit:
        # mean = (M+1) + 1/b_tail - 1 -> b_tail = 1/max(mean - M, 1)
        mean_len = 1.0 / b[f]
        b_tail = 1.0 / max(mean_len - M, 1.0)
        b_tail = min(b_tail, 0.9)
        A[s_phase(fi, M), s_phase(fi, M)] = 1.0 - b_tail
        A[s_phase(fi, M), 0] = b_tail
    return np.log(np.maximum(A, 1e-300))


def expand_L(L5):
    n = L5.shape[0]
    L = np.zeros((n, NS))
    for fi in range(NFAM):
        col = L5[:, 1 + fi]
        for m in range(M + 1):
            L[:, s_phase(fi, m)] = col
    return L


def _lse_cols(m):
    mx = m.max(axis=0)
    return mx + np.log(np.exp(m - mx[None, :]).sum(axis=0))


def _lse_rows(m):
    mx = m.max(axis=1)
    return mx + np.log(np.exp(m - mx[:, None]).sum(axis=1))


def score_mindur(doc_obs, P):
    logA = build_logA(P)
    a_tot = sum(min(v * rb.FA, 0.02) for v in P["a"].values())
    pi = np.full(NS, 1e-12)
    pi[0] = max(1.0 - a_tot * 100, 1e-6)
    for fi in range(NFAM):
        # entering mid-span at doc start: spread over phases
        for m in range(M + 1):
            pi[s_phase(fi, m)] = a_tot * 100 / (NFAM * (M + 1))
    pi /= pi.sum()
    lpi = np.log(pi)
    out = []
    for obs in doc_obs:
        L5 = hmm.emission_llr(obs, P)
        L = expand_L(L5)
        n = L.shape[0]
        la = np.empty((n, NS)); la[0] = lpi + L[0]
        for i in range(1, n):
            la[i] = L[i] + _lse_cols(la[i - 1][:, None] + logA)
        lb = np.zeros((n, NS))
        for i in range(n - 2, -1, -1):
            lb[i] = _lse_rows(logA + (L[i + 1] + lb[i + 1])[None, :])
        lp = la + lb
        lp -= lp.max(axis=1, keepdims=True)
        lo = _lse_rows(lp[:, 1:]) - lp[:, 0]
        Lb = rb.bonus_llr_all(obs, P)
        out.append(lo + rb.OWN_W_UNMASKED * Lb[:, 1:].max(axis=1))
    return out


def main():
    print(f"=== v15 candidate: min-duration phase chains (M={M}) ===")
    tr_rows, tr_obs = k2.load_split2("train")
    va_rows, va_obs = k2.load_split2("validation")
    tr_docs = [(o, r["labels"]) for o, r in zip(tr_obs, tr_rows)]

    P = rb.em_fit(tr_docs)
    t = hmm.pooled_tpr(score_mindur(tr_obs, P), tr_rows)
    v = hmm.pooled_tpr(score_mindur(va_obs, P), va_rows)
    print(f"  train {t:.4f} ({t-BASE_TRAIN:+.4f} vs v11)   "
          f"val {v:.4f} ({v-BASE_VAL:+.4f} vs v11)")

    if t > BASE_TRAIN and v > BASE_VAL:
        print("  BOTH SPLITS UP -> refit train+val, write test scores")
        all_docs = tr_docs + [(o, r["labels"]) for o, r in zip(va_obs, va_rows)]
        P_all = rb.em_fit(all_docs)
        te_rows, te_obs = k2.load_split2("test")
        s_te = score_mindur(te_obs, P_all)
        hmm.write_scores(te_rows, s_te,
                         os.path.join(HERE, "scores_test_mindur.jsonl"))
    else:
        print("  gate NOT passed -> no test scores written")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        M = int(sys.argv[1])
        NS = 1 + NFAM * (M + 1)
    main()
