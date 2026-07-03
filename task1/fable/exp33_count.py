"""Experiment 33: span-count-conditioned semi-Markov.

Docs have an empirical span-count pmf (0:4,1:4,2:8,3:24,4:44,5:52,6:44 in 180
docs) — far tighter than the geometric count implied by per-token entry. Tilt
the semi-Markov posterior toward the empirical count prior via exact
count-indexed forward/backward and per-count reweighting
lambda(c) = pi(c) / P_model(c).

Arms: A = v9 ref; N = count prior (4 fams); N5 = count prior + dark 5th family
(zero emission) so deficit docs can place unseen spans.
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

CMAX = 8          # count states 0..CMAX-1 (7+ pooled into last)


def fit_count_prior(docs):
    pi = np.full(CMAX, 0.25)                  # light smoothing
    for d in docs:
        c = min(len(emp_llr.spans_of(d["y"], 1)), CMAX - 1)
        pi[c] += 1.0
    return pi / pi.sum()


def semimarkov_logodds_count(L, durs, dpmf, pe, fam_p, pi, scale=1.0,
                             pe_mult=1.0):
    """Count-indexed forward/backward; posterior reweighted so the doc-level
    segment-count marginal matches pi."""
    n, K = L.shape
    pe_ = min(pe * pe_mult, 0.2)
    log_stay = np.log1p(-pe_)
    log_pe = np.log(pe_)
    sel = durs <= n
    Ldur = durs[sel]; Pd = dpmf[sel]
    if Ldur.size == 0:
        return np.zeros(n)
    Pd = Pd / Pd.sum()
    logPd = np.log(np.maximum(Pd, 1e-12))
    logfam = np.log(np.maximum(fam_p, 1e-12))
    C = np.concatenate([np.zeros((1, K)), np.cumsum(L * scale, 0)], 0)
    ND = len(Ldur)

    NEG = -1e30

    def lse(v):
        mx = np.max(v)
        if mx <= NEG / 2:
            return NEG
        return mx + np.log(np.exp(v - mx).sum())

    # seg entry score per (start s, dur di): logsumexp over families
    # precompute segf[s, di]
    segf = np.full((n + 1, ND), NEG)
    for di in range(ND):
        d_ = Ldur[di]
        ss = np.arange(0, n - d_ + 1)
        if len(ss) == 0:
            continue
        seg = C[ss + d_][:, None, :] - C[ss][:, None, :]      # (S,1,K)
        m = seg[:, 0, :] + logfam[None, :]
        mx = m.max(1)
        segf[ss, di] = mx + np.log(np.exp(m - mx[:, None]).sum(1)) \
            + log_pe + logPd[di]

    # forward: f[j, c]
    f = np.full((n + 1, CMAX), NEG)
    f[0, 0] = 0.0
    for j in range(1, n + 1):
        v = f[j - 1] + log_stay                               # clean step
        acc = [v]
        for di in range(ND):
            s = j - Ldur[di]
            if s < 0 or segf[s, di] <= NEG / 2:
                continue
            w = np.full(CMAX, NEG)
            w[1:] = f[s, :-1] + segf[s, di]
            w[CMAX - 1] = np.logaddexp(w[CMAX - 1],
                                       f[s, CMAX - 1] + segf[s, di])
            acc.append(w)
        M = np.stack(acc, 0)
        mx = M.max(0)
        f[j] = np.where(mx > NEG / 2,
                        mx + np.log(np.exp(M - mx[None]).sum(0)), NEG)
    # backward: b[j, r] = suffix mass with r more segments placed
    b = np.full((n + 1, CMAX), NEG)
    b[n, 0] = 0.0
    for j in range(n - 1, -1, -1):
        acc = [b[j + 1] + log_stay]
        for di in range(ND):
            e = j + Ldur[di]
            if e > n or segf[j, di] <= NEG / 2:
                continue
            w = np.full(CMAX, NEG)
            w[1:] = b[e, :-1] + segf[j, di]
            w[CMAX - 1] = np.logaddexp(w[CMAX - 1],
                                       b[e, CMAX - 1] + segf[j, di])
            acc.append(w)
        M = np.stack(acc, 0)
        mx = M.max(0)
        b[j] = np.where(mx > NEG / 2,
                        mx + np.log(np.exp(M - mx[None]).sum(0)), NEG)
    # model count marginal + tilt
    Zc = f[n]                                   # log Z(c)
    mzc = Zc.max()
    Pc = np.exp(Zc - mzc); Pc /= Pc.sum()
    lam = np.log(np.maximum(pi, 1e-9)) - np.log(np.maximum(Pc, 1e-12))
    lam = np.clip(lam, -12, 12)
    logZt = lse(Zc + lam)
    # tilted-count pairing weight: for a segment with c before and r after,
    # total count = c + r + 1 -> weight lam[min(c+r+1, CMAX-1)]
    LAM = np.full((CMAX, CMAX), NEG)
    for c in range(CMAX):
        for r in range(CMAX):
            t = min(c + r + 1, CMAX - 1)
            LAM[c, r] = lam[t]
    post = np.zeros(n)
    for di in range(ND):
        d_ = Ldur[di]
        for s in range(0, n - d_ + 1):
            if segf[s, di] <= NEG / 2:
                continue
            e = s + d_
            fa = f[s]; bb = b[e]
            M = fa[:, None] + bb[None, :] + LAM + segf[s, di]
            lp = lse(M.ravel()) - logZt
            if lp > -25:
                post[s:e] += np.exp(min(lp, 0.0))
    post = np.clip(post, 1e-12, 1 - 1e-9)
    return np.log(post / (1 - post))


def run(n_repeats=2, k=6):
    acc = {v: [] for v in ("A", "N", "N5")}
    starts = np.zeros(len(DOCS) + 1, int)
    for i, d in enumerate(DOCS):
        starts[i + 1] = starts[i] + d["n"]
    for rep in range(n_repeats):
        t0 = time.time()
        rng = np.random.default_rng(rep)
        perm = rng.permutation(uniq)
        fold_of = {gg_: i % k for i, gg_ in enumerate(perm)}
        docfold = np.array([fold_of[uniq[i]] for i in range(len(DOCS))])
        oofs = {v: np.zeros(len(y)) for v in ("A", "N", "N5")}
        for fo in range(k):
            fit_docs = [DOCS[i] for i in range(len(DOCS)) if docfold[i] != fo]
            Tg, Tt, _ = emp_llr.fit_tables(fit_docs)
            tabs = argmax_llr.fit_match_tables(fit_docs)
            JL = fit_joint(fit_docs)
            durs, dpmf, pe, fam_p = fit_duration_trans(fit_docs)
            pi = fit_count_prior(fit_docs)
            fam5 = np.concatenate([fam_p * 0.92, [0.08]])
            for di in range(len(DOCS)):
                if docfold[di] != fo:
                    continue
                d = DOCS[di]
                L = doc_L_joint(d, Tg, Tt, tabs, JL)
                sl = slice(starts[di], starts[di + 1])
                oofs["A"][sl] = semimarkov_logodds(L, durs, dpmf, pe, fam_p,
                                                   1.0, 0.5)
                oofs["N"][sl] = semimarkov_logodds_count(
                    L, durs, dpmf, pe, fam_p, pi, 1.0, 0.5)
                L5 = np.concatenate([L, np.zeros((len(L), 1), np.float32)], 1)
                oofs["N5"][sl] = semimarkov_logodds_count(
                    L5, durs, dpmf, pe, fam5, pi, 1.0, 0.5)
        for v in ("A", "N", "N5"):
            acc[v].append(tpr_at_fpr(oofs[v], y))
            np.save(f"exp33_oof_{v}.npy", oofs[v])
        print(f"rep{rep} [{time.time()-t0:.0f}s] " +
              " ".join(f"{v}={acc[v][-1]:.4f}" for v in ("A", "N", "N5")),
              flush=True)
    print("\n=== summary ===")
    for v in ("A", "N", "N5"):
        a = np.array(acc[v])
        print(f"{v}: {a.mean():.4f} ± {a.std():.4f}")


if __name__ == "__main__":
    run()
