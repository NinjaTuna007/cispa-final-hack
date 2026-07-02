#!/usr/bin/env python3
"""v15 candidate: explicit-duration semi-Markov model (HSMM).

Dataset regularity (train AND val): span lengths are drawn from a canonical
set {31, 47, 63, 95, 159, 320} (~93% of spans; min 24, max 320). A
geometric duration (even with the fb=3 exit-rate hack) cannot represent a
multimodal length law with a hard minimum. The HSMM scores every candidate
segment (start s, duration d, family f) as
    boundary_mass(s) + log pi_f + log P_dur(d) + sum of emission LLRs
and marginalizes exactly. Clean stays geometric; span->span adjacency is
allowed (observed gap-0 pairs). Truncation at doc end uses the duration
survival function.

Token score = logit of P(any wm | doc) + the v11 unmasked own-token bonus.
Emissions/EM identical to v11 (rb.em_fit). Duration prior POOLED over all
span lengths (families share the canonical grid; per-family counts are too
thin), smoothed 0.9 empirical + 0.1 uniform on [24, 320].

Gate: BOTH train > 0.3978 and val > 0.4447 (v13, the best submitted single
model). Ensemble/count wrappers can stack later if this lands.
"""
import importlib.util
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

BASE_TRAIN, BASE_VAL = 0.3978, 0.4447
DMIN, DMAX = 24, 320
PC0 = 0.9          # P(doc starts clean)

spec = importlib.util.spec_from_file_location("rb", os.path.join(HERE, "run_best.py"))
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)
k2, hmm = rb.k2, rb.hmm

NFAM = hmm.NF - 1
LSE = np.logaddexp


def fit_structure(doc_list):
    """Duration histogram (pooled), q_ss (span->span adjacency), a_tot."""
    dur = np.zeros(DMAX + 2)
    n_spans, n_adjacent, n_clean = 0, 0, 0
    for _, labels in doc_list:
        y = np.asarray(labels, int)
        n_clean += int((y == 0).sum())
        sp = hmm.spans_of(y)
        for k, (i, j) in enumerate(sp):
            d = min(max(j - i, DMIN), DMAX)
            dur[d] += 1
            n_spans += 1
            if k + 1 < len(sp) and sp[k + 1][0] == j:
                n_adjacent += 1
    emp = dur[DMIN:DMAX + 1] / max(dur.sum(), 1)
    uni = np.full(DMAX - DMIN + 1, 1.0 / (DMAX - DMIN + 1))
    pd = 0.9 * emp + 0.1 * uni
    pd /= pd.sum()
    lpd = np.log(pd)                                  # index: d - DMIN
    surv = np.concatenate([np.cumsum(pd[::-1])[::-1], [1e-300]])
    lsd_ge = np.log(np.maximum(surv, 1e-300))         # log P(d >= DMIN+idx)
    q_ss = max(n_adjacent, 1) / max(n_spans, 1)
    a_tot = n_spans / max(n_clean, 1)
    return lpd, lsd_ge, np.log(q_ss), np.log1p(-q_ss), a_tot


def hsmm_logodds(L5, lpi_f, lpd, lsd_ge, lqss, lqcc, a_tot):
    """Exact HSMM posterior log-odds of wm per token. L5: (n,5) LLRs."""
    n = L5.shape[0]
    la = np.log(a_tot)
    lna = np.log1p(-a_tot)
    # per-family cumulative emission sums, CS[f][t] = sum L5[:t, f+1]
    CS = np.concatenate([np.zeros((1, NFAM)), np.cumsum(L5[:, 1:], axis=0)])
    ds = np.arange(DMIN, DMAX + 1)

    sm = np.full(n, -np.inf)      # segment starts at t (boundary mass)
    ac = np.full(n, -np.inf)      # token t clean
    ae = np.full((n, NFAM), -np.inf)   # span ends at t (per family)
    sm[0] = np.log(1.0 - PC0)
    ac[0] = np.log(PC0)
    for t in range(n):
        if t > 0:
            prev_end = ae[t - 1].max()
            if prev_end > -np.inf:
                pe = prev_end + np.log(np.exp(ae[t - 1] - prev_end).sum())
            else:
                pe = -np.inf
            sm[t] = LSE(ac[t - 1] + la, pe + lqss)
            ac[t] = LSE(ac[t - 1] + lna, pe + lqcc)
        dmax_t = min(DMAX, t + 1)
        if dmax_t >= DMIN:
            dd = ds[ds <= dmax_t]
            s_idx = t - dd + 1
            base = sm[s_idx] + lpd[dd - DMIN]
            for f in range(NFAM):
                seg = CS[t + 1, f] - CS[s_idx, f]
                v = base + lpi_f[f] + seg
                mx = v.max()
                if mx > -np.inf:
                    ae[t, f] = mx + np.log(np.exp(v - mx).sum())

    # truncated final span: starts at s, runs to n-1, true d > n-1-s
    def trunc_term():
        out = -np.inf
        smax = n - 1
        smin = max(0, n - DMAX)
        s_idx = np.arange(smin, smax + 1)
        run = n - s_idx                       # observed length
        ok = run >= 1
        s_idx, run = s_idx[ok], run[ok]
        li = np.clip(run + 1 - DMIN, 0, DMAX - DMIN + 1)
        base = sm[s_idx] + lsd_ge[li]
        for f in range(NFAM):
            seg = CS[n, f] - CS[s_idx, f]
            v = base + lpi_f[f] + seg
            mx = v.max()
            if mx > -np.inf:
                out = LSE(out, mx + np.log(np.exp(v - mx).sum()))
        return out

    lt = trunc_term()
    Z = LSE(LSE(ac[n - 1], _lse_vec(ae[n - 1])), lt)

    # backward
    bc = np.full(n + 1, -np.inf)   # obs after t given clean at t; bc[n]=boundary
    bb = np.full(n + 1, -np.inf)   # segment starts at t (incl. its emissions)
    bc[n - 1] = 0.0
    bb[n] = -np.inf
    after_cache = np.full(n + 1, -np.inf)
    after_cache[n] = 0.0
    for t in range(n - 1, -1, -1):
        # bb[t]
        dmax_t = min(DMAX, n - t)
        acc = -np.inf
        if dmax_t >= DMIN:
            dd = ds[ds <= dmax_t]
            e_idx = t + dd                    # first position after segment
            aft = after_cache[e_idx]
            base = lpd[dd - DMIN] + aft
            for f in range(NFAM):
                seg = CS[e_idx, f] - CS[t, f]
                v = base + lpi_f[f] + seg
                mx = v.max()
                if mx > -np.inf:
                    acc = LSE(acc, mx + np.log(np.exp(v - mx).sum()))
        # truncated: span from t to n-1 with true d > n-t
        run = n - t
        li = min(run + 1 - DMIN, DMAX - DMIN + 1)
        if li >= 0:
            for f in range(NFAM):
                seg = CS[n, f] - CS[t, f]
                acc = LSE(acc, lpi_f[f] + lsd_ge[max(li, 0)] + seg)
        bb[t] = acc
        if t < n - 1:
            bc[t] = LSE(lna + bc[t + 1], la + bb[t + 1])
        after_cache[t] = LSE(lqcc + bc[t], lqss + bb[t]) if t < n else 0.0

    # token-level wm posterior via segment accumulation (difference array)
    pw = np.zeros(n + 1)
    for t in range(n):
        dmax_t = min(DMAX, t + 1)
        if dmax_t < DMIN:
            continue
        dd = ds[ds <= dmax_t]
        s_idx = t - dd + 1
        e_idx = t + 1
        aft = after_cache[e_idx] if e_idx <= n else 0.0
        base = sm[s_idx] + lpd[dd - DMIN] + aft
        for f in range(NFAM):
            seg = CS[t + 1, f] - CS[s_idx, f]
            w = np.exp(np.clip(base + lpi_f[f] + seg - Z, -700, 50))
            np.add.at(pw, s_idx, w)
            pw[t + 1] -= w.sum()
    # truncated segments cover [s, n-1]
    smin = max(0, n - DMAX)
    s_idx = np.arange(smin, n)
    run = n - s_idx
    li = np.clip(run + 1 - DMIN, 0, DMAX - DMIN + 1)
    base = sm[s_idx] + lsd_ge[li]
    for f in range(NFAM):
        seg = CS[n, f] - CS[s_idx, f]
        w = np.exp(np.clip(base + lpi_f[f] + seg - Z, -700, 50))
        np.add.at(pw, s_idx, w)
        pw[n] -= w.sum()
    p = np.clip(np.cumsum(pw[:n]), 1e-12, 1 - 1e-12)
    return np.log(p) - np.log1p(-p)


def _lse_vec(v):
    mx = v.max()
    if mx == -np.inf:
        return -np.inf
    return mx + np.log(np.exp(v - mx).sum())


def score_hsmm(doc_obs, P, struct):
    lpd, lsd_ge, lqss, lqcc, a_tot = struct
    a = {f: min(v * rb.FA, 0.02) for f, v in P["a"].items()}
    tot = sum(a.values())
    lpi_f = np.log(np.array([a[f] / tot for f in hmm.STATES[1:]]))
    out = []
    for obs in doc_obs:
        L5 = hmm.emission_llr(obs, P)
        lo = hsmm_logodds(L5, lpi_f, lpd, lsd_ge, lqss, lqcc,
                          min(a_tot * rb.FA, 0.05))
        Lb = rb.bonus_llr_all(obs, P)
        out.append(np.clip(lo, -30, 30)
                   + rb.OWN_W_UNMASKED * Lb[:, 1:].max(axis=1))
    return out


def main():
    print("=== v15 candidate: explicit-duration HSMM (canonical span lengths) ===")
    tr_rows, tr_obs = k2.load_split2("train")
    va_rows, va_obs = k2.load_split2("validation")
    tr_docs = [(o, r["labels"]) for o, r in zip(tr_obs, tr_rows)]

    P = rb.em_fit(tr_docs)
    struct = fit_structure(tr_docs)
    print(f"  q_ss={np.exp(struct[2]):.3f}  a_tot={struct[4]:.5f}")
    t = hmm.pooled_tpr(score_hsmm(tr_obs, P, struct), tr_rows)
    v = hmm.pooled_tpr(score_hsmm(va_obs, P, struct), va_rows)
    print(f"  train {t:.4f} ({t-BASE_TRAIN:+.4f} vs v13)   "
          f"val {v:.4f} ({v-BASE_VAL:+.4f} vs v13)")

    if t > BASE_TRAIN and v > BASE_VAL:
        print("  BOTH SPLITS UP -> refit train+val, write test scores")
        all_docs = tr_docs + [(o, r["labels"]) for o, r in zip(va_obs, va_rows)]
        P_all = rb.em_fit(all_docs)
        struct_all = fit_structure(all_docs)
        te_rows, te_obs = k2.load_split2("test")
        s_te = score_hsmm(te_obs, P_all, struct_all)
        hmm.write_scores(te_rows, s_te,
                         os.path.join(HERE, "scores_test_hsmm.jsonl"))
    else:
        print("  gate NOT passed -> no test scores written")


if __name__ == "__main__":
    main()
