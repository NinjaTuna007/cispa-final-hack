#!/usr/bin/env python3
"""v13 candidate: span-COUNT-augmented HMM with the empirical count prior.

Dataset regularity (train AND val, identical): per-doc span counts follow
{0:2, 1:2, 2:4, 3:12, 4:22, 5:26, 6:22}/90 — the generator fixes the span
count distribution; 96% of docs have >=2 spans, 78% have >=4. The flat HMM
treats span entries as independent rare events, so a doc where 5 spans are
obvious and a 6th is marginal gets no help on the 6th. Augmenting the state
with the number of spans entered so far (capped at 6) and weighting the
TERMINAL forward state by the empirical count prior propagates doc-level
count evidence into every token's posterior via the backward pass.

States: (clean, k) k=0..6 and (fam, k) fam in {g,t,kgw,uni} k=1..6 -> 31.
Transitions: (clean,k) -> (fam, min(k+1,6)) rate a_f; (fam,k) -> (clean,k)
rate b_f; diagonal stays. Emissions replicate the flat 5-state table.

Gate: BOTH train > 0.3926 and val > 0.4426 (v11; the ensemble v12 is a
separate axis and can be re-run on top if this lands).
"""
import importlib.util
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

BASE_TRAIN, BASE_VAL = 0.3926, 0.4426
KMAX = 6

spec = importlib.util.spec_from_file_location("rb", os.path.join(HERE, "run_best.py"))
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)
k2, hmm = rb.k2, rb.hmm

NFAM = hmm.NF - 1   # 4

# state index: clean k -> k (0..6); fam f (0..3), k (1..6) -> 7 + f*6 + (k-1)
NS = (KMAX + 1) + NFAM * KMAX


def s_clean(k):
    return k


def s_fam(f, k):
    return 7 + f * KMAX + (k - 1)


def count_prior(doc_list):
    cnt = np.zeros(KMAX + 1)
    for _, labels in doc_list:
        y = np.asarray(labels, int)
        n = min(len(hmm.spans_of(y)), KMAX)
        cnt[n] += 1
    cnt += 0.5                      # smoothing
    return cnt / cnt.sum()


def build_logA(P):
    a = {f: min(v * rb.FA, 0.02) for f, v in P["a"].items()}
    b = {f: min(v * rb.FB, 0.5) for f, v in P["b"].items()}
    A = np.zeros((NS, NS))
    fams = hmm.STATES[1:]
    a_tot = sum(a.values())
    for k in range(KMAX + 1):
        A[s_clean(k), s_clean(k)] = 1.0 - a_tot
        for fi, f in enumerate(fams):
            kk = min(k + 1, KMAX)
            A[s_clean(k), s_fam(fi, kk)] = a[f]
    for fi, f in enumerate(fams):
        for k in range(1, KMAX + 1):
            A[s_fam(fi, k), s_fam(fi, k)] = 1.0 - b[f]
            A[s_fam(fi, k), s_clean(k)] = b[f]
    return np.log(np.maximum(A, 1e-300))


def expand_L(L5):
    """(n,5) flat emissions -> (n,NS)."""
    n = L5.shape[0]
    L = np.zeros((n, NS))
    for fi in range(NFAM):
        col = L5[:, 1 + fi]
        for k in range(1, KMAX + 1):
            L[:, s_fam(fi, k)] = col
    return L


def _lse_cols(m):
    mx = m.max(axis=0)
    return mx + np.log(np.exp(m - mx[None, :]).sum(axis=0))


def _lse_rows(m):
    mx = m.max(axis=1)
    return mx + np.log(np.exp(m - mx[:, None]).sum(axis=1))


def score_count(doc_obs, P, log_cprior):
    logA = build_logA(P)
    # initial: clean,0 dominant; small mass in each (fam,1)
    a_tot = sum(P["a"].values())
    pi = np.full(NS, 1e-12)
    pi[s_clean(0)] = 1.0 - a_tot * 100
    for fi in range(NFAM):
        pi[s_fam(fi, 1)] = a_tot * 100 / NFAM
    pi = np.maximum(pi, 1e-12)
    pi /= pi.sum()
    lpi = np.log(pi)
    # terminal count weight per state
    term = np.zeros(NS)
    for k in range(KMAX + 1):
        term[s_clean(k)] = log_cprior[k]
    for fi in range(NFAM):
        for k in range(1, KMAX + 1):
            term[s_fam(fi, k)] = log_cprior[k]

    wm_cols = np.array([s_fam(fi, k) for fi in range(NFAM)
                        for k in range(1, KMAX + 1)])
    cl_cols = np.array([s_clean(k) for k in range(KMAX + 1)])

    out = []
    for obs in doc_obs:
        L5 = hmm.emission_llr(obs, P)
        L = expand_L(L5)
        n = L.shape[0]
        la = np.empty((n, NS))
        la[0] = lpi + L[0]
        for i in range(1, n):
            la[i] = L[i] + _lse_cols(la[i - 1][:, None] + logA)
        lb = np.empty((n, NS))
        lb[n - 1] = term
        for i in range(n - 2, -1, -1):
            lb[i] = _lse_rows(logA + (L[i + 1] + lb[i + 1])[None, :])
        lp = la + lb
        lp -= lp.max(axis=1, keepdims=True)
        lo = _lse_rows(lp[:, wm_cols]) - _lse_rows(lp[:, cl_cols])
        Lb = rb.bonus_llr_all(obs, P)
        out.append(lo + rb.OWN_W_UNMASKED * Lb[:, 1:].max(axis=1))
    return out


def main():
    print(f"=== v13 candidate: count-augmented HMM (KMAX={KMAX}) ===")
    tr_rows, tr_obs = k2.load_split2("train")
    va_rows, va_obs = k2.load_split2("validation")
    tr_docs = [(o, r["labels"]) for o, r in zip(tr_obs, tr_rows)]

    P = rb.em_fit(tr_docs)
    cp = count_prior(tr_docs)
    print("  count prior:", np.round(cp, 3))
    lcp = np.log(cp)
    t = hmm.pooled_tpr(score_count(tr_obs, P, lcp), tr_rows)
    v = hmm.pooled_tpr(score_count(va_obs, P, lcp), va_rows)
    print(f"  train {t:.4f} ({t-BASE_TRAIN:+.4f})   val {v:.4f} ({v-BASE_VAL:+.4f})")

    if t > BASE_TRAIN and v > BASE_VAL:
        print("  BOTH SPLITS UP -> refit train+val, write test scores")
        all_docs = tr_docs + [(o, r["labels"]) for o, r in zip(va_obs, va_rows)]
        P_all = rb.em_fit(all_docs)
        lcp_all = np.log(count_prior(all_docs))
        te_rows, te_obs = k2.load_split2("test")
        s_te = score_count(te_obs, P_all, lcp_all)
        hmm.write_scores(te_rows, s_te,
                         os.path.join(HERE, "scores_test_count.jsonl"))
    else:
        print("  gate NOT passed -> no test scores written")


if __name__ == "__main__":
    main()
