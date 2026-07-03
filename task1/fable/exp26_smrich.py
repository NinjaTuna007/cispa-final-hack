"""Experiment 26: semi-Markov enrichments (paired, 2 reps):
  A: v8 reference (shared duration pmf, standard emissions)
  B: family-specific duration pmfs
  C: emissions + extra argmax temp-variant channels (mg_T09/T12 for gumbel)
  D: B + C
"""
import numpy as np, time
import warnings
warnings.filterwarnings("ignore")
from lab import load_trainval, tpr_at_fpr
import emp_llr, argmax_llr, kgw_llr
from emp_llr import spans_of
from exp22_hmm2 import doc_state_llrs
from exp24_semimarkov import semimarkov_logodds

X, y, g, names, *_ = load_trainval()
DOCS = emp_llr.load_docs("train") + emp_llr.load_docs("validation")
split_of = {d["id"]: ("train" if d["id"].startswith("train") else "validation")
            for d in DOCS}
argmax_llr.attach_argmax(DOCS, split_of)
kgw_llr.attach_kgw_mass(DOCS, split_of)
uniq = np.unique(g)


def classify_span(d, i, j):
    m1 = d["mg"][i:j]; m2 = d["mt"][i:j]; mk = d["mk"][i:j]
    zs = [((d["sg"][i:j][m1].mean() - 1) / np.sqrt(1 / max(m1.sum(), 1))) if m1.any() else -9,
          ((d["st"][i:j][m2].mean() - 1) / np.sqrt(.5 / max(m2.sum(), 1))) if m2.any() else -9,
          ((d["gk"][i:j][mk].mean() - .25) / np.sqrt(.1875 / max(mk.sum(), 1))) if mk.any() else -9,
          (d["gu"][i:j].mean() - .5) / np.sqrt(.25 / (j - i))]
    return int(np.argmax(zs))


def fit_dur_fam(docs):
    """Per-family duration pmfs on a shared support + pe + fam_p."""
    lens = {f: [] for f in range(4)}
    all_lens = []
    n_span = 0; tot_clean = 0
    fam_n = np.ones(4)
    for d in docs:
        tot_clean += int((d["y"] == 0).sum())
        for (i, j) in spans_of(d["y"], 1):
            n_span += 1; all_lens.append(j - i)
            f = classify_span(d, i, j)
            fam_n[f] += 1; lens[f].append(j - i)
    vals, cnts = np.unique(np.array(all_lens), return_counts=True)
    durs = vals[cnts >= 2]
    extra = np.arange(24, 341, 4)
    support = np.unique(np.concatenate([durs, extra]))
    pmfs = np.zeros((4, len(support)))
    for f in range(4):
        lf = np.array(lens[f]) if lens[f] else np.array(all_lens)
        for L in lf:
            idx = np.searchsorted(support, L)
            idx = min(idx, len(support) - 1)
            pmfs[f, idx] += 1
        pmfs[f] = pmfs[f] / pmfs[f].sum() * 0.93
        pmfs[f] += 0.07 / len(support)
        pmfs[f] /= pmfs[f].sum()
    pe = min(n_span / max(tot_clean, 1), 0.1)
    return support.astype(int), pmfs, pe, fam_n / fam_n.sum()


def sm_logodds_fam(L, durs, pmfs, pe, fam_p, scale=1.0, pm=0.5):
    """semi-Markov with per-family duration pmfs."""
    n = len(L)
    pe_ = min(pe * pm, 0.2)
    log_stay = np.log1p(-pe_); log_pe = np.log(pe_)
    keep = durs <= n
    Ldur = durs[keep]; P = pmfs[:, keep]
    if Ldur.size == 0:
        return np.zeros(n)
    P = P / P.sum(1, keepdims=True)
    logP = np.log(np.maximum(P, 1e-12))          # (4, D)
    logfam = np.log(np.maximum(fam_p, 1e-12))
    C = np.concatenate([np.zeros((1, 4)), np.cumsum(L * scale, 0)], 0)
    NEG = -1e30
    a = np.full(n + 1, NEG); a[0] = 0.0
    for j in range(1, n + 1):
        terms = [a[j - 1] + log_stay]
        for di in range(len(Ldur)):
            s = j - Ldur[di]
            if s < 0:
                continue
            seg = C[j] - C[s]
            m = a[s] + log_pe + logP[:, di] + logfam + seg
            mx = m.max()
            terms.append(mx + np.log(np.exp(m - mx).sum()))
        mx = max(terms)
        a[j] = mx + np.log(sum(np.exp(t - mx) for t in terms))
    b = np.full(n + 1, NEG); b[n] = 0.0
    for j in range(n - 1, -1, -1):
        terms = [log_stay + b[j + 1]]
        for di in range(len(Ldur)):
            e = j + Ldur[di]
            if e > n:
                continue
            seg = C[e] - C[j]
            m = log_pe + logP[:, di] + logfam + seg
            mx = m.max()
            terms.append(mx + np.log(np.exp(m - mx).sum()) + b[e])
        mx = max(terms)
        b[j] = mx + np.log(sum(np.exp(t - mx) for t in terms))
    logZ = a[n]
    post = np.zeros(n)
    for di in range(len(Ldur)):
        d_ = Ldur[di]
        for s in range(0, n - d_ + 1):
            e = s + d_
            seg = C[e] - C[s]
            m = a[s] + log_pe + logP[:, di] + logfam + seg
            mx = m.max()
            lp = mx + np.log(np.exp(m - mx).sum()) + b[e] - logZ
            if lp > -25:
                post[s:e] += np.exp(min(lp, 0.0))
    post = np.clip(post, 1e-12, 1 - 1e-9)
    return np.log(post / (1 - post))


def fit_amx(docs, zmin=2.0):
    """extra gumbel argmax variants (T09 col3, T12 col5) rates by p-bin."""
    from emp_llr import NP_
    out = {}
    for col in (3, 5):
        g1c = np.full(NP_, 1.0); g1n = np.full(NP_, 2.0)
        g0c = np.full(NP_, 1.0); g0n = np.full(NP_, 2.0)
        for d in docs:
            pb = d["pb"]; F = d["am"]
            m = (d["y"] == 0) & d["mg"]
            np.add.at(g0c, pb[m], F[m, col]); np.add.at(g0n, pb[m], 1.0)
            for (i, j) in spans_of(d["y"], 1):
                if classify_span(d, i, j) != 0:
                    continue
                m1 = d["mg"][i:j]
                sel = np.arange(i, j)[m1]
                np.add.at(g1c, pb[sel], F[sel, col]); np.add.at(g1n, pb[sel], 1.0)
        out[col] = (np.clip(g1c / g1n, 0.02, 0.98), np.clip(g0c / g0n, 0.02, 0.98))
    return out


def doc_L_rich(d, Tg, Tt, tabs, amx):
    L = doc_state_llrs(d, Tg, Tt, tabs).copy()
    pb = d["pb"]; F = d["am"]
    for col, (p1, p0) in amx.items():
        bit = F[:, col] > 0.5
        l = np.where(bit, np.log(p1[pb] / p0[pb]), np.log((1 - p1[pb]) / (1 - p0[pb])))
        L[:, 0] += np.where(d["mg"], 0.5 * l, 0.0)   # damped: correlated with T10 bit
    return L


def run(n_repeats=2, k=6):
    acc = {v: [] for v in "ABCD"}
    for rep in range(n_repeats):
        t0 = time.time()
        rng = np.random.default_rng(rep)
        perm = rng.permutation(uniq)
        fold_of = {gg_: i % k for i, gg_ in enumerate(perm)}
        docfold = np.array([fold_of[uniq[i]] for i in range(len(DOCS))])
        oofs = {v: np.zeros(len(y)) for v in "ABCD"}
        for f in range(k):
            fit_docs = [DOCS[i] for i in range(len(DOCS)) if docfold[i] != f]
            Tg, Tt, _ = emp_llr.fit_tables(fit_docs)
            tabs = argmax_llr.fit_match_tables(fit_docs)
            amx = fit_amx(fit_docs)
            support, pmfs, pe, fam_p = fit_dur_fam(fit_docs)
            shared = pmfs.mean(0); shared /= shared.sum()
            pos = 0
            for di_, d in enumerate(DOCS):
                sl = slice(pos, pos + d["n"]); pos += d["n"]
                if docfold[di_] != f:
                    continue
                L0 = doc_state_llrs(d, Tg, Tt, tabs)
                L1 = doc_L_rich(d, Tg, Tt, tabs, amx)
                shared_p = np.tile(shared, (4, 1))
                oofs["A"][sl] = sm_logodds_fam(L0, support, shared_p, pe, fam_p)
                oofs["B"][sl] = sm_logodds_fam(L0, support, pmfs, pe, fam_p)
                oofs["C"][sl] = sm_logodds_fam(L1, support, shared_p, pe, fam_p)
                oofs["D"][sl] = sm_logodds_fam(L1, support, pmfs, pe, fam_p)
        for v in "ABCD":
            acc[v].append(tpr_at_fpr(oofs[v], y))
            np.save(f"exp26_oof_{v}.npy", oofs[v])
        print(f"rep{rep} [{time.time()-t0:.0f}s] " +
              " ".join(f"{v}={acc[v][-1]:.4f}" for v in "ABCD"), flush=True)
    print("\n=== summary ===")
    for v in "ABCD":
        a = np.array(acc[v])
        print(f"{v}: {a.mean():.4f} ± {a.std():.4f}")


if __name__ == "__main__":
    run()
