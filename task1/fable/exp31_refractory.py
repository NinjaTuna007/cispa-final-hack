"""Experiment 31: refractory gap prior in the semi-Markov.

Observation: labeled spans are separated by >=~12 clean tokens; the current
model allows back-to-back segments, which lets the decoder tile weak evidence.
Add a hard refractory period: after a segment ends, the next G tokens must be
clean (truncated at doc end).

Arms: G=0 (exact v9 reference), G=6, G=12, G=20. Emissions = v9 (joint table).
Paired 2-rep grouped OOF.
"""
import numpy as np, time
import warnings
warnings.filterwarnings("ignore")
from lab import load_trainval, tpr_at_fpr
import emp_llr, argmax_llr, kgw_llr
from exp24_semimarkov import fit_duration_trans, semimarkov_logodds
from exp28_joint import fit_joint, doc_L_joint

X, y, g, names, *_ = load_trainval()
DOCS = emp_llr.load_docs("train") + emp_llr.load_docs("validation")
split_of = {d["id"]: ("train" if d["id"].startswith("train") else "validation")
            for d in DOCS}
argmax_llr.attach_argmax(DOCS, split_of)
kgw_llr.attach_kgw_mass(DOCS, split_of)
uniq = np.unique(g)

GAPS = (0, 6, 12, 20)


def _lse(m):
    mx = np.max(m)
    return mx + np.log(np.exp(m - mx).sum())


def semimarkov_logodds_gap(L, durs, dpmf, pe, fam_p, scale=1.0, pe_mult=1.0,
                           gap=0):
    """Semi-Markov forward-backward with a refractory gap of `gap` forced-clean
    tokens after every segment (truncated at doc end)."""
    if gap == 0:
        return semimarkov_logodds(L, durs, dpmf, pe, fam_p, scale, pe_mult)
    n = len(L)
    pe_ = min(pe * pe_mult, 0.2)
    log_stay = np.log1p(-pe_)
    log_pe = np.log(pe_)
    sel = durs <= n
    Ldur = durs[sel]
    Pd = dpmf[sel]
    if Ldur.size == 0:
        return np.zeros(n)
    Pd = Pd / Pd.sum()
    logPd = np.log(np.maximum(Pd, 1e-12))
    logfam = np.log(np.maximum(fam_p, 1e-12))
    C = np.concatenate([np.zeros((1, 4)), np.cumsum(L * scale, 0)], 0)

    NEG = -1e30
    # f[j] = log P(prefix 0..j-1, position j starts "free clean"), j=0..n.
    # A segment [s, e) is followed by min(gap, n-e) forced clean tokens; it
    # feeds f[e+gap] (interior) or the special terminal mass (e+gap > n).
    f = np.full(n + 1, NEG)
    f[0] = 0.0
    for j in range(1, n + 1):
        terms = [f[j - 1] + log_stay]
        if j < n:
            e = j - gap                      # segment must end exactly at e
            if e >= 1:
                for di in range(len(Ldur)):
                    s = e - Ldur[di]
                    if s < 0 or f[s] <= NEG / 2:
                        continue
                    m = f[s] + log_pe + logPd[di] + logfam + (C[e] - C[s])
                    terms.append(_lse(m) + gap * log_stay)
        else:
            # terminal: segments ending at e in (n-gap, n] (truncated gap)
            for e in range(max(1, n - gap + 1), n + 1):
                for di in range(len(Ldur)):
                    s = e - Ldur[di]
                    if s < 0 or f[s] <= NEG / 2:
                        continue
                    m = f[s] + log_pe + logPd[di] + logfam + (C[e] - C[s])
                    terms.append(_lse(m) + (n - e) * log_stay)
            # plus segments ending earlier that already passed through f
            e = n - gap
            if e >= 1:
                for di in range(len(Ldur)):
                    s = e - Ldur[di]
                    if s < 0 or f[s] <= NEG / 2:
                        continue
                    m = f[s] + log_pe + logPd[di] + logfam + (C[e] - C[s])
                    terms.append(_lse(m) + gap * log_stay)
        mx = max(terms)
        f[j] = mx + np.log(sum(np.exp(t - mx) for t in terms))
    # b[j] = log P(suffix j..n-1 | position j starts free)
    b = np.full(n + 1, NEG)
    b[n] = 0.0
    for j in range(n - 1, -1, -1):
        terms = [log_stay + b[j + 1]]
        for di in range(len(Ldur)):
            e = j + Ldur[di]
            if e > n:
                continue
            m = log_pe + logPd[di] + logfam + (C[e] - C[j])
            g_ = min(gap, n - e)
            nxt = b[e + g_] if e + g_ <= n else 0.0
            terms.append(_lse(m) + g_ * log_stay + nxt)
        mx = max(terms)
        b[j] = mx + np.log(sum(np.exp(t - mx) for t in terms))
    logZ = b[0]
    post = np.zeros(n)
    for di in range(len(Ldur)):
        d_ = Ldur[di]
        for s in range(0, n - d_ + 1):
            if f[s] <= NEG / 2:
                continue
            e = s + d_
            m = f[s] + log_pe + logPd[di] + logfam + (C[e] - C[s])
            g_ = min(gap, n - e)
            tail = g_ * log_stay + (b[e + g_] if e + g_ <= n else 0.0)
            lp = _lse(m) + tail - logZ
            if lp > -25:
                post[s:e] += np.exp(min(lp, 0.0))
    post = np.clip(post, 1e-12, 1 - 1e-9)
    return np.log(post / (1 - post))


def run(n_repeats=2, k=6):
    acc = {G: [] for G in GAPS}
    starts = np.zeros(len(DOCS) + 1, int)
    for i, d in enumerate(DOCS):
        starts[i + 1] = starts[i] + d["n"]
    for rep in range(n_repeats):
        t0 = time.time()
        rng = np.random.default_rng(rep)
        perm = rng.permutation(uniq)
        fold_of = {gg_: i % k for i, gg_ in enumerate(perm)}
        docfold = np.array([fold_of[uniq[i]] for i in range(len(DOCS))])
        oofs = {G: np.zeros(len(y)) for G in GAPS}
        for fo in range(k):
            fit_docs = [DOCS[i] for i in range(len(DOCS)) if docfold[i] != fo]
            Tg, Tt, _ = emp_llr.fit_tables(fit_docs)
            tabs = argmax_llr.fit_match_tables(fit_docs)
            JL = fit_joint(fit_docs)
            durs, dpmf, pe, fam_p = fit_duration_trans(fit_docs)
            for di in range(len(DOCS)):
                if docfold[di] != fo:
                    continue
                d = DOCS[di]
                L = doc_L_joint(d, Tg, Tt, tabs, JL)
                for G in GAPS:
                    oofs[G][starts[di]:starts[di+1]] = semimarkov_logodds_gap(
                        L, durs, dpmf, pe, fam_p, 1.0, 0.5, G)
        for G in GAPS:
            acc[G].append(tpr_at_fpr(oofs[G], y))
            np.save(f"exp31_oof_G{G}.npy", oofs[G])
        print(f"rep{rep} [{time.time()-t0:.0f}s] " +
              " ".join(f"G{G}={acc[G][-1]:.4f}" for G in GAPS), flush=True)
    print("\n=== summary ===")
    for G in GAPS:
        a = np.array(acc[G])
        print(f"G={G}: {a.mean():.4f} ± {a.std():.4f}")


if __name__ == "__main__":
    run()
