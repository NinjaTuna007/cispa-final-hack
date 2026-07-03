"""Experiment 24: explicit-duration semi-Markov decode.

Generative story: clean tokens (emission LLR 0) with per-token prob (1-pe) of
staying clean; with prob pe enter a wm segment: family f ~ fam_p, duration
d ~ empirical pmf over span lengths (quantized {31,47,63,95,127,159,320} + rest),
segment emission = sum of family LLRs; then back to clean.

Token score = log-odds that the token is inside some wm segment, from the exact
semi-Markov forward-backward over segment hypotheses.
Same grouped OOF protocol; compare vs tuned HMM (0.4366).
"""
import numpy as np, time
import warnings
warnings.filterwarnings("ignore")
from lab import load_trainval, tpr_at_fpr
import emp_llr, argmax_llr, kgw_llr
from exp22_hmm2 import doc_state_llrs

X, y, g, names, *_ = load_trainval()
DOCS = emp_llr.load_docs("train") + emp_llr.load_docs("validation")
split_of = {d["id"]: ("train" if d["id"].startswith("train") else "validation")
            for d in DOCS}
argmax_llr.attach_argmax(DOCS, split_of)
kgw_llr.attach_kgw_mass(DOCS, split_of)
uniq = np.unique(g)


def fit_duration_trans(docs):
    lens = []
    n_span = 0; tot_clean = 0
    fam_n = np.ones(4)
    for d in docs:
        tot_clean += int((d["y"] == 0).sum())
        for (i, j) in emp_llr.spans_of(d["y"], 1):
            lens.append(j - i); n_span += 1
            zs = []
            m1 = d["mg"][i:j]; m2 = d["mt"][i:j]; mk = d["mk"][i:j]
            zs.append(((d["sg"][i:j][m1].mean() - 1) / np.sqrt(1 / max(m1.sum(), 1))) if m1.any() else -9)
            zs.append(((d["st"][i:j][m2].mean() - 1) / np.sqrt(.5 / max(m2.sum(), 1))) if m2.any() else -9)
            zs.append(((d["gk"][i:j][mk].mean() - .25) / np.sqrt(.1875 / max(mk.sum(), 1))) if mk.any() else -9)
            zs.append((d["gu"][i:j].mean() - .5) / np.sqrt(.25 / (j - i)))
            fam_n[int(np.argmax(zs))] += 1
    lens = np.array(lens)
    # duration support: observed unique lengths with count>=2, plus fill bins
    vals, cnts = np.unique(lens, return_counts=True)
    keep = cnts >= 2
    durs = vals[keep]
    pmf = cnts[keep].astype(float)
    # smoothing: 5% of mass spread over 24..340 in steps of 4 (irregular lens)
    extra = np.arange(24, 341, 4)
    durs_all = np.concatenate([durs, extra])
    pmf_all = np.concatenate([pmf / pmf.sum() * 0.95,
                              np.full(len(extra), 0.05 / len(extra))])
    # merge duplicates
    uu = np.unique(durs_all)
    pm = np.zeros(len(uu))
    for dd, pp in zip(durs_all, pmf_all):
        pm[np.searchsorted(uu, dd)] += pp
    pe = min(n_span / max(tot_clean, 1), 0.1)
    return uu.astype(int), pm / pm.sum(), pe, fam_n / fam_n.sum()


def semimarkov_logodds(L, durs, dpmf, pe, fam_p, scale=1.0, pe_mult=1.0):
    """L: (n,4) per-token per-family LLR. Returns (n,) log-odds in-wm."""
    n = len(L)
    pe_ = min(pe * pe_mult, 0.2)
    log_stay = np.log1p(-pe_)
    log_pe = np.log(pe_)
    Ldur = durs[durs <= n]
    Pd = dpmf[durs <= n]
    if Ldur.size == 0:
        return np.zeros(n)
    Pd = Pd / Pd.sum()
    logPd = np.log(np.maximum(Pd, 1e-12))
    logfam = np.log(np.maximum(fam_p, 1e-12))
    C = np.concatenate([np.zeros((1, 4)), np.cumsum(L * scale, 0)], 0)  # (n+1,4)

    NEG = -1e30
    # forward: a[j] = log P(prefix tokens 0..j-1, position j starts in clean)
    a = np.full(n + 1, NEG); a[0] = 0.0
    # segment bookkeeping for backward+posterior
    for j in range(1, n + 1):
        best = a[j - 1] + log_stay          # token j-1 clean
        terms = [best]
        # segment ending at j-1: start s = j-d
        for di in range(len(Ldur)):
            d_ = Ldur[di]
            s = j - d_
            if s < 0:
                continue
            seg = C[j] - C[s]               # (4,)
            m = a[s] + log_pe + logPd[di] + logfam + seg
            terms.append(np.max(m) + np.log(np.exp(m - np.max(m)).sum()))
        mx = max(terms)
        a[j] = mx + np.log(sum(np.exp(t - mx) for t in terms))
    # backward: b[j] = log P(tokens j..n-1 | position j starts clean)
    b = np.full(n + 1, NEG); b[n] = 0.0
    for j in range(n - 1, -1, -1):
        terms = [log_stay + b[j + 1]]
        for di in range(len(Ldur)):
            d_ = Ldur[di]
            e = j + d_
            if e > n:
                continue
            seg = C[e] - C[j]
            m = log_pe + logPd[di] + logfam + seg
            mm = np.max(m) + np.log(np.exp(m - np.max(m)).sum())
            terms.append(mm + b[e])
        mx = max(terms)
        b[j] = mx + np.log(sum(np.exp(t - mx) for t in terms))
    logZ = a[n]
    # token posterior of being inside a segment: accumulate segment posteriors
    post = np.zeros(n)                      # prob space accumulation
    for di in range(len(Ldur)):
        d_ = Ldur[di]
        for s in range(0, n - d_ + 1):
            e = s + d_
            seg = C[e] - C[s]
            m = a[s] + log_pe + logPd[di] + logfam + seg
            lm = np.max(m) + np.log(np.exp(m - np.max(m)).sum())
            lp = lm + b[e] - logZ
            if lp > -25:
                post[s:e] += np.exp(min(lp, 0.0))
    post = np.clip(post, 1e-12, 1 - 1e-9)
    return np.log(post / (1 - post))


def run(n_repeats=2, k=6):
    accS, accS2 = [], []
    for rep in range(n_repeats):
        t0 = time.time()
        rng = np.random.default_rng(rep)
        perm = rng.permutation(uniq)
        fold_of = {gg_: i % k for i, gg_ in enumerate(perm)}
        docfold = np.array([fold_of[uniq[i]] for i in range(len(DOCS))])
        oofS = np.zeros(len(y)); oofS2 = np.zeros(len(y))
        for f in range(k):
            fit_docs = [DOCS[i] for i in range(len(DOCS)) if docfold[i] != f]
            Tg, Tt, _ = emp_llr.fit_tables(fit_docs)
            tabs = argmax_llr.fit_match_tables(fit_docs)
            durs, dpmf, pe, fam_p = fit_duration_trans(fit_docs)
            pos = 0
            for di_, d in enumerate(DOCS):
                sl = slice(pos, pos + d["n"]); pos += d["n"]
                if docfold[di_] != f:
                    continue
                L = doc_state_llrs(d, Tg, Tt, tabs)
                oofS[sl] = semimarkov_logodds(L, durs, dpmf, pe, fam_p, 1.0, 0.5)
                oofS2[sl] = semimarkov_logodds(L, durs, dpmf, pe, fam_p, 0.9, 0.5)
        accS.append(tpr_at_fpr(oofS, y)); accS2.append(tpr_at_fpr(oofS2, y))
        print(f"rep{rep} [{time.time()-t0:.0f}s] semiMK(s=1.0)={accS[-1]:.4f} "
              f"semiMK(s=0.9)={accS2[-1]:.4f}", flush=True)
        np.save("exp24_oof_last.npy", oofS)
    print(f"\nsemiMK s1.0: {np.mean(accS):.4f} ± {np.std(accS):.4f}  (HMM ref 0.4366)")
    print(f"semiMK s0.9: {np.mean(accS2):.4f} ± {np.std(accS2):.4f}")


if __name__ == "__main__":
    run()
