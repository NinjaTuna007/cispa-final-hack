#!/usr/bin/env python3
"""EXACT-DURATION semi-Markov scorer (menu HSMM) — the span-length goldmine.

Dataset regularity nobody exploited: span lengths are drawn from a DISCRETE
MENU {24, 31, 47, 63, 95, 159, 320} — 94% of all 792 train+val spans hit the
menu EXACTLY (63x163, 159x158, 95x145, 47x133, 320x73, 31x64, 24x5); the
kill-listed "Erlang-2 duration states" was a SMOOTH duration model, which is
why it failed — the true duration prior is a 7-point atom set. An exact-menu
semi-Markov model is a matched filter: a span is scored as one block of
exactly L tokens, so (a) the boundary halo dies (the +0.06-val oracle prize
that CUSUM/erosion/trimming could never touch — FPs adjacent to a span are
simply OUTSIDE the block), and (b) weak spans get pooled evidence over
exactly the right window.

Model per doc: alternating clean gaps (token-by-token, per-token continue
log-prob log(1-a_tot)) and span blocks (family f, length L in MENU):
block weight = log a_f + log P_f(L) + sum of per-token emission LLRs.
Count augmentation (v13) kept: k = spans-so-far (cap 6), terminal weight =
empirical count prior. End-truncated spans allowed (3 observed). Emissions,
EM fitting, fa-scaling, own-token bonus: identical to v13/run_best (pure
duration-model comparison).

Gate vs v13 (same emissions + count prior, geometric durations):
BASE train 0.3978 / val 0.4447.
"""
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_TRAIN, BASE_VAL = 0.3978, 0.4447
KMAX = 6
MENU = np.array([24, 31, 47, 63, 95, 159, 320])

spec = importlib.util.spec_from_file_location("rb", os.path.join(HERE, "run_best.py"))
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)
k2, hmm = rb.k2, rb.hmm
NFAM = hmm.NF - 1

spec2 = importlib.util.spec_from_file_location("cp", os.path.join(HERE, "ablate_countprior.py"))
cp = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(cp)
cp.rb, cp.k2, cp.hmm = rb, k2, hmm


def duration_prior(doc_list, P):
    """Per-family menu probs from EM-absorbed span assignments (Laplace 0.5).
    Off-menu lengths snap to the nearest menu atom for fitting."""
    logA = hmm.transition_matrix(P)
    lpi = rb._log_pi(P)
    cnt = np.full((NFAM, len(MENU)), 0.5)
    for obs, labels in doc_list:
        y = np.asarray(labels, int)
        for (i, j) in hmm.spans_of(y):
            fam = hmm.assign_family(obs, i, j)
            if fam == "unknown":
                L5 = hmm.emission_llr(obs, P)
                pf = hmm._full_posterior(L5, logA, lpi)[i:j].mean(axis=0)
                kk = int(np.argmax(pf[1:])) + 1
                if pf[kk] <= rb.EM_THR:
                    continue
                fam = hmm.STATES[kk]
            fi = hmm.STATES.index(fam) - 1
            li = int(np.argmin(np.abs(MENU - (j - i))))
            cnt[fi, li] += 1
    return cnt / cnt.sum(axis=1, keepdims=True)


def score_hsmm(doc_obs, P, log_cprior, log_dur):
    a = {f: min(v * rb.FA, 0.02) for f, v in P["a"].items()}
    fams = hmm.STATES[1:]
    log_a = np.array([np.log(a[f]) for f in fams])          # (NFAM,)
    a_tot = sum(a.values())
    log_stay = np.log(1.0 - a_tot)
    NL = len(MENU)

    out = []
    for obs in doc_obs:
        L5 = hmm.emission_llr(obs, P)                        # (n, 5)
        n = L5.shape[0]
        # per-family cumulative LLR: cum[f][t] = sum of LLR_f over [0, t)
        cum = np.zeros((NFAM, n + 1))
        for fi in range(NFAM):
            cum[fi, 1:] = np.cumsum(L5[:, 1 + fi])

        NEG = -1e18
        # forward: alpha[k, t] = log-mass, clean boundary at t with k spans used
        alpha = np.full((KMAX + 1, n + 1), NEG)
        alpha[0, 0] = 0.0
        # backward: beta[k, t] = log-mass of suffix from clean boundary at t
        # (computed after forward)
        for t in range(n):
            col = alpha[:, t]
            if np.all(col <= NEG / 2):
                continue
            # clean step
            np.logaddexp(alpha[:, t + 1], col + log_stay, out=alpha[:, t + 1])
            # span insertions
            for li, Ld in enumerate(MENU):
                e = t + int(Ld)
                if e > n:
                    break   # menu sorted; truncation handled at terminal
                for fi in range(NFAM):
                    w = col + log_a[fi] + log_dur[fi, li] + (cum[fi, e] - cum[fi, t])
                    shifted = np.full(KMAX + 1, NEG)
                    shifted[1:] = w[:-1]
                    shifted[KMAX] = np.logaddexp(shifted[KMAX], w[KMAX])
                    np.logaddexp(alpha[:, e], shifted, out=alpha[:, e])

        # terminal: count prior; plus end-truncated span endings
        term_k = log_cprior.copy()

        beta = np.full((KMAX + 1, n + 1), NEG)
        beta[:, n] = term_k
        # allow end-truncated spans: from boundary t, span to n (any menu L > n-t)
        # weight: log a_f + log P(L) + cumLLR to n, then terminal with k+1
        for t in range(n - 1, -1, -1):
            acc = beta[:, t + 1] + log_stay          # clean step
            for li, Ld in enumerate(MENU):
                e = t + int(Ld)
                for fi in range(NFAM):
                    if e <= n:
                        w = log_a[fi] + log_dur[fi, li] + (cum[fi, e] - cum[fi, t])
                        nxt = beta[:, e]
                    else:
                        # truncated: covers [t, n), then terminal
                        w = log_a[fi] + log_dur[fi, li] + (cum[fi, n] - cum[fi, t])
                        nxt = term_k
                    inc = np.full(KMAX + 1, NEG)
                    inc[:-1] = w + nxt[1:]
                    inc[KMAX] = np.logaddexp(inc[KMAX], w + nxt[KMAX])
                    acc = np.logaddexp(acc, inc)
            beta[:, t] = acc

        logZ = _lse(alpha[:, 0] + beta[:, 0])
        # token coverage marginals via interval difference array
        cover = np.zeros(n + 1)
        for t in range(n):
            col = alpha[:, t]
            if np.all(col <= NEG / 2):
                continue
            for li, Ld in enumerate(MENU):
                e = t + int(Ld)
                ee = min(e, n)
                for fi in range(NFAM):
                    w = col + log_a[fi] + log_dur[fi, li] + (cum[fi, ee] - cum[fi, t])
                    if e <= n:
                        tot = _lse(np.concatenate([
                            (w[:-1] + beta[1:, e]),
                            [w[KMAX] + beta[KMAX, e]]]))
                    else:
                        tot = _lse(np.concatenate([
                            (w[:-1] + term_k[1:]),
                            [w[KMAX] + term_k[KMAX]]]))
                    p = np.exp(min(tot - logZ, 0.0))
                    if p > 1e-12:
                        cover[t] += p
                        cover[ee] -= p
        pcov = np.clip(np.cumsum(cover[:-1]), 1e-9, 1 - 1e-9)
        lo = np.log(pcov) - np.log1p(-pcov)
        Lb = rb.bonus_llr_all(obs, P)
        out.append(lo + rb.OWN_W_UNMASKED * Lb[:, 1:].max(axis=1))
    return out


def _lse(v):
    m = v.max()
    if m <= -1e17:
        return -1e18
    return m + np.log(np.exp(v - m).sum())


def main():
    only_eval = "--eval-only" in sys.argv
    print(f"=== menu-HSMM: exact span-length menu {MENU.tolist()} + count prior ===")
    tr_rows, tr_obs = k2.load_split2("train")
    va_rows, va_obs = k2.load_split2("validation")
    tr_docs = [(o, r["labels"]) for o, r in zip(tr_obs, tr_rows)]

    P = rb.em_fit(tr_docs)
    lcp = np.log(cp.count_prior(tr_docs))
    dur = duration_prior(tr_docs, P)
    print("  duration prior per family:")
    for fi, f in enumerate(hmm.STATES[1:]):
        print(f"   {f:9s}", np.round(dur[fi], 3))
    ldur = np.log(dur)

    t = hmm.pooled_tpr(score_hsmm(tr_obs, P, lcp, ldur), tr_rows)
    v = hmm.pooled_tpr(score_hsmm(va_obs, P, lcp, ldur), va_rows)
    print(f"  train {t:.4f} ({t-BASE_TRAIN:+.4f} vs v13)   "
          f"val {v:.4f} ({v-BASE_VAL:+.4f} vs v13)")

    if not only_eval and t > BASE_TRAIN and v > BASE_VAL:
        print("  BOTH SPLITS UP -> refit train+val, write test scores")
        all_docs = tr_docs + [(o, r["labels"]) for o, r in zip(va_obs, va_rows)]
        P_all = rb.em_fit(all_docs)
        lcp_all = np.log(cp.count_prior(all_docs))
        ldur_all = np.log(duration_prior(all_docs, P_all))
        te_rows, te_obs = k2.load_split2("test")
        s_te = score_hsmm(te_obs, P_all, lcp_all, ldur_all)
        hmm.write_scores(te_rows, s_te,
                         os.path.join(HERE, "scores_test_hsmm.jsonl"))
    elif not only_eval:
        print("  gate NOT passed -> no test scores (rerun with --eval-only to iterate)")


if __name__ == "__main__":
    main()
