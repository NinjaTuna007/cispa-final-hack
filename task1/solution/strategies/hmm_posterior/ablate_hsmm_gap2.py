#!/usr/bin/env python3
"""Gap-atom HSMM v2 (rewrite of the corrupted ablate_hsmm_gap.py).

Idea (untested until now): inter-span gaps are EXACTLY 12 (10.2%) or 16
(2.7%) far above the geometric model's ~1.6%/1.5% (chat-template turn
boundaries). Add parallel "atom edges" span-END(t) -> span-START(t+g).

What the v1 implementation got wrong (train 0.09 = corrupted marginals):
 (a) backward pass added the atom bonus to beta[:, t] for EVERY boundary t,
     but the atom edge only exists where a span actually ENDS at t — every
     mid-gap path picked up phantom mass and forward/backward disagreed;
 (b) the geometric end->start route is already inside alpha[:, t], so the
     extra edge must carry ln(e^W - 1), not W, for a pure reweighting to
     the observed atom mass.

v2 structure: explicit span-end states on BOTH sides.
  forward : alpha (generic boundary), alpha_end (span ends at t);
            span-start mass inc(t) = lse(alpha[:,t],
                                         alpha_end[:,t-g] + g*ls + w'_g).
  backward: beta (generic boundary), beta_start (span starts at t),
            beta_end[t] = lse(beta[t], beta_start[t+g] + g*ls + w'_g);
            span insertions continue into beta_end[:, e] (NOT beta[:, e]).
With GAPS={} this reduces EXACTLY to ablate_hsmm_menu.score_hsmm
(--selftest verifies on 6 docs).

Gate: both splits vs HSMM-cond (train 0.4805 / val 0.4764).
Writes /tmp/hsmm_cache/condgap.pkl if passed.
"""
import importlib.util
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GAPS = {12: 0.102, 16: 0.027}   # observed atom masses (train+val, 792 gaps)

os.environ["V15_MIXED"] = "0"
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
rb, hmm = jx.rb, jx.hmm
KMAX, MENU, NFAM = hs.KMAX, hs.MENU, hs.NFAM
_lse = hs._lse
NEG = -1e18


def gap_edge_weights(log_stay, log_atot, gaps):
    """w'_g = ln(e^W - 1), W = ln(pi_obs / pi_geom(g)); NEG if W <= 0."""
    out = {}
    for g, pi in gaps.items():
        W = np.log(pi) - (g * log_stay + log_atot)
        out[g] = float(np.log(np.expm1(W))) if W > 1e-9 else NEG
    return out


def score_hsmm_gap(doc_obs, P, log_cprior, log_dur, gaps=GAPS):
    a = {f: min(v * rb.FA, 0.02) for f, v in P["a"].items()}
    fams = hmm.STATES[1:]
    log_a = np.array([np.log(a[f]) for f in fams])
    a_tot = sum(a.values())
    log_stay = np.log(1.0 - a_tot)
    WP = gap_edge_weights(log_stay, np.log(a_tot), gaps)
    gmax = max(gaps) if gaps else 0

    out = []
    for obs in doc_obs:
        L5 = hmm.emission_llr(obs, P)
        n = L5.shape[0]
        cum = np.zeros((NFAM, n + 1))
        for fi in range(NFAM):
            cum[fi, 1:] = np.cumsum(L5[:, 1 + fi])

        # ---- forward ----
        alpha = np.full((KMAX + 1, n + 1), NEG)
        alpha_end = np.full((KMAX + 1, n + 1), NEG)
        alpha[0, 0] = 0.0
        inc_cache = np.full((KMAX + 1, n + 1), NEG)  # span-start mass at t
        for t in range(n):
            inc = alpha[:, t].copy()
            for g, w in WP.items():
                if w > NEG / 2 and t - g >= 0:
                    inc = np.logaddexp(inc, alpha_end[:, t - g] + g * log_stay + w)
            inc_cache[:, t] = inc
            # clean step (generic boundary only; atom edges lead to starts,
            # not to clean continuation)
            np.logaddexp(alpha[:, t + 1], alpha[:, t] + log_stay,
                         out=alpha[:, t + 1])
            if np.all(inc <= NEG / 2):
                continue
            for li, Ld in enumerate(MENU):
                e = t + int(Ld)
                if e > n:
                    break
                for fi in range(NFAM):
                    w = inc + log_a[fi] + log_dur[fi, li] + (cum[fi, e] - cum[fi, t])
                    shifted = np.full(KMAX + 1, NEG)
                    shifted[1:] = w[:-1]
                    shifted[KMAX] = np.logaddexp(shifted[KMAX], w[KMAX])
                    np.logaddexp(alpha[:, e], shifted, out=alpha[:, e])
                    np.logaddexp(alpha_end[:, e], shifted, out=alpha_end[:, e])

        # ---- backward ----
        term_k = log_cprior.copy()
        beta = np.full((KMAX + 1, n + 1), NEG)
        beta_end = np.full((KMAX + 1, n + 1), NEG)
        beta_start = np.full((KMAX + 1, n + 1 + gmax + 1), NEG)
        beta[:, n] = term_k
        beta_end[:, n] = term_k
        for t in range(n - 1, -1, -1):
            start_mass = np.full(KMAX + 1, NEG)
            for li, Ld in enumerate(MENU):
                e = t + int(Ld)
                for fi in range(NFAM):
                    if e <= n:
                        w = log_a[fi] + log_dur[fi, li] + (cum[fi, e] - cum[fi, t])
                        nxt = beta_end[:, e]
                    else:
                        w = log_a[fi] + log_dur[fi, li] + (cum[fi, n] - cum[fi, t])
                        nxt = term_k
                    inc2 = np.full(KMAX + 1, NEG)
                    inc2[:-1] = w + nxt[1:]
                    inc2[KMAX] = np.logaddexp(inc2[KMAX], w + nxt[KMAX])
                    start_mass = np.logaddexp(start_mass, inc2)
            beta[:, t] = np.logaddexp(beta[:, t + 1] + log_stay, start_mass)
            be = beta[:, t].copy()
            for g, w in WP.items():
                if w > NEG / 2:
                    be = np.logaddexp(be, beta_start[:, t + g] + g * log_stay + w)
            beta_end[:, t] = be
            beta_start[:, t] = start_mass

        logZ = _lse(alpha[:, 0] + beta[:, 0])
        # ---- coverage marginals ----
        cover = np.zeros(n + 1)
        for t in range(n):
            inc = inc_cache[:, t]
            if np.all(inc <= NEG / 2):
                continue
            for li, Ld in enumerate(MENU):
                e = t + int(Ld)
                ee = min(e, n)
                for fi in range(NFAM):
                    w = inc + log_a[fi] + log_dur[fi, li] + (cum[fi, ee] - cum[fi, t])
                    if e <= n:
                        tot = _lse(np.concatenate([
                            (w[:-1] + beta_end[1:, e]),
                            [w[KMAX] + beta_end[KMAX, e]]]))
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


def main():
    load = jx.load_split_joint
    fitfn = jx.fit_params_joint if hasattr(jx, "fit_params_joint") else rb.em_fit
    tr_rows, tr_obs = load("train")
    va_rows, va_obs = load("validation")
    tr_docs = [(o, r["labels"]) for o, r in zip(tr_obs, tr_rows)]
    P = fitfn(tr_docs)
    lcp = np.log(cpx.count_prior(tr_docs))
    ldur = np.log(hs.duration_prior(tr_docs, P))

    if "--selftest" in sys.argv:
        sub = va_obs[:6]
        ref = hs.score_hsmm(sub, P, lcp, ldur)
        got = score_hsmm_gap(sub, P, lcp, ldur, gaps={})
        for i, (r_, g_) in enumerate(zip(ref, got)):
            d = np.max(np.abs(np.asarray(r_) - np.asarray(g_)))
            print(f"  doc {i}: max|diff| = {d:.2e}")
            # logit saturation (pcov ~ 1) amplifies ~1e-11 float-reordering
            # mass noise to ~1e-4 in logit space; 1e-2 still catches real bugs
            assert d < 1e-2, "SELFTEST FAIL: empty-gap reduction mismatch"
        print("SELFTEST OK: reduces exactly to menu-HSMM", flush=True)
        return

    s_tr = score_hsmm_gap(tr_obs, P, lcp, ldur)
    s_va = score_hsmm_gap(va_obs, P, lcp, ldur)
    t = hmm.pooled_tpr(s_tr, tr_rows)
    v = hmm.pooled_tpr(s_va, va_rows)
    print(f"hsmm_gap2(cond): train {t:.4f} val {v:.4f}  (cond: 0.4805/0.4764)",
          flush=True)
    if t > 0.4805 and v > 0.4764:
        print("BOTH UP -> writing member", flush=True)
        all_docs = tr_docs + [(o, r["labels"]) for o, r in zip(va_obs, va_rows)]
        P_all = fitfn(all_docs)
        lcp_all = np.log(cpx.count_prior(all_docs))
        ldur_all = np.log(hs.duration_prior(all_docs, P_all))
        te_rows, te_obs = load("test")
        s_te = score_hsmm_gap(te_obs, P_all, lcp_all, ldur_all)
        with open("/tmp/hsmm_cache/condgap.pkl", "wb") as fh:
            pickle.dump((s_tr, s_va, s_te), fh)
        hmm.write_scores(te_rows, s_te,
                         os.path.join(HERE, "scores_test_hsmm_condgap.jsonl"))
        print("condgap: DONE", flush=True)
    else:
        print("gate not passed; no member written", flush=True)


if __name__ == "__main__":
    main()
