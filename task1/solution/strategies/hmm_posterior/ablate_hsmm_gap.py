#!/usr/bin/env python3
"""Gap-atom HSMM: menu-HSMM + exact-gap bonuses for the {12, 16} template
gaps (10.2% / 2.7% of inter-span gaps are EXACTLY 12/16 tokens — chat-template
turn boundaries; geometric gap model gives them ~1.6%/1.5%).

Implementation: track span-END masses (alpha_end / beta_start); at each span
START t, inject additional incoming mass alpha_end[k][t-g] + g*log_stay + W_g
for g in {12, 16}, with W_g = ln(pi_g_observed / pi_g_geometric) — a pure
reweighting of gap-exactly-g paths. Symmetric term in the backward pass.
Evaluated over cond emissions (the strongest single base).
Gate: both splits vs HSMM-cond (train 0.4805 / val 0.4764).
"""
import importlib.util
import os
import pickle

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


def score_hsmm_gap(doc_obs, P, log_cprior, log_dur):
    a = {f: min(v * rb.FA, 0.02) for f, v in P["a"].items()}
    fams = hmm.STATES[1:]
    log_a = np.array([np.log(a[f]) for f in fams])
    a_tot = sum(a.values())
    log_stay = np.log(1.0 - a_tot)
    NL = len(MENU)
    # premium per atom gap g: ln(pi_obs / pi_geom), pi_geom = (1-a)^g * a
    W = {g: np.log(pi) - (g * log_stay + np.log(a_tot)) for g, pi in GAPS.items()}

    out = []
    NEG = -1e18
    for obs in doc_obs:
        L5 = hmm.emission_llr(obs, P)
        n = L5.shape[0]
        cum = np.zeros((NFAM, n + 1))
        for fi in range(NFAM):
            cum[fi, 1:] = np.cumsum(L5[:, 1 + fi])

        alpha = np.full((KMAX + 1, n + 1), NEG)
        alpha_end = np.full((KMAX + 1, n + 1), NEG)   # span-completion masses
        alpha[0, 0] = 0.0
        for t in range(n):
            # incoming atom-gap paths into a span STARTING at t
            inc = alpha[:, t].copy()
            for g, w in W.items():
                if t - g >= 0:
                    inc = np.logaddexp(inc, alpha_end[:, t - g] + g * log_stay + w)
            np.logaddexp(alpha[:, t + 1], alpha[:, t] + log_stay, out=alpha[:, t + 1])
            for li, Ld in enumerate(MENU):
                e = t + int(Ld)
                if e > n:
                    break
                for fi in range(NFAM):
                    wgt = inc + log_a[fi] + log_dur[fi, li] + (cum[fi, e] - cum[fi, t])
                    shifted = np.full(KMAX + 1, NEG)
                    shifted[1:] = wgt[:-1]
                    shifted[KMAX] = np.logaddexp(shifted[KMAX], wgt[KMAX])
                    np.logaddexp(alpha[:, e], shifted, out=alpha[:, e])
                    np.logaddexp(alpha_end[:, e], shifted, out=alpha_end[:, e])

        term_k = log_cprior.copy()
        beta = np.full((KMAX + 1, n + 1), NEG)
        beta_start = np.full((KMAX + 1, n + 2 + max(GAPS)), NEG)  # span-start masses
        beta[:, n] = term_k
        for t in range(n - 1, -1, -1):
            acc = beta[:, t + 1] + log_stay
            start_mass = np.full(KMAX + 1, NEG)   # mass of spans starting AT t
            for li, Ld in enumerate(MENU):
                e = t + int(Ld)
                for fi in range(NFAM):
                    if e <= n:
                        w = log_a[fi] + log_dur[fi, li] + (cum[fi, e] - cum[fi, t])
                        nxt = beta[:, e]
                    else:
                        w = log_a[fi] + log_dur[fi, li] + (cum[fi, n] - cum[fi, t])
                        nxt = term_k
                    inc2 = np.full(KMAX + 1, NEG)
                    inc2[:-1] = w + nxt[1:]
                    inc2[KMAX] = np.logaddexp(inc2[KMAX], w + nxt[KMAX])
                    acc = np.logaddexp(acc, inc2)
                    start_mass = np.logaddexp(start_mass, inc2)
            # atom-gap paths: a span END at t can jump to a span START at t+g
            for g, w in W.items():
                if t + g <= n:
                    acc = np.logaddexp(acc, beta_start[:, t + g] + g * log_stay + w)
            beta[:, t] = acc
            beta_start[:, t] = start_mass

        logZ = _lse(alpha[:, 0] + beta[:, 0])
        cover = np.zeros(n + 1)
        for t in range(n):
            inc = alpha[:, t].copy()
            for g, w in W.items():
                if t - g >= 0:
                    inc = np.logaddexp(inc, alpha_end[:, t - g] + g * log_stay + w)
            if np.all(inc <= NEG / 2):
                continue
            for li, Ld in enumerate(MENU):
                e = t + int(Ld)
                ee = min(e, n)
                for fi in range(NFAM):
                    wgt = inc + log_a[fi] + log_dur[fi, li] + (cum[fi, ee] - cum[fi, t])
                    if e <= n:
                        tot = _lse(np.concatenate([(wgt[:-1] + beta[1:, e]),
                                                   [wgt[KMAX] + beta[KMAX, e]]]))
                    else:
                        tot = _lse(np.concatenate([(wgt[:-1] + term_k[1:]),
                                                   [wgt[KMAX] + term_k[KMAX]]]))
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
    s_tr = score_hsmm_gap(tr_obs, P, lcp, ldur)
    s_va = score_hsmm_gap(va_obs, P, lcp, ldur)
    t = hmm.pooled_tpr(s_tr, tr_rows)
    v = hmm.pooled_tpr(s_va, va_rows)
    print(f"hsmm_gap(cond): train {t:.4f} val {v:.4f}  (cond: 0.4805/0.4764)", flush=True)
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
        print("condgap: DONE", flush=True)
    else:
        print("gate not passed; no member written", flush=True)


if __name__ == "__main__":
    main()
