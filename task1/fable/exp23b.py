"""Experiment 23: HMM knobs — llr scale, p_enter/p_exit multipliers, per-family
exit rates. Grouped OOF (3 reps), HMM-alone log-odds."""
import numpy as np, time, itertools
import warnings
warnings.filterwarnings("ignore")
from lab import load_trainval, tpr_at_fpr, smooth_doc
import emp_llr, argmax_llr, kgw_llr
from exp22_hmm2 import doc_state_llrs, fit_trans

X, y, g, names, *_ = load_trainval()
DOCS = emp_llr.load_docs("train") + emp_llr.load_docs("validation")
split_of = {d["id"]: ("train" if d["id"].startswith("train") else "validation")
            for d in DOCS}
argmax_llr.attach_argmax(DOCS, split_of)
kgw_llr.attach_kgw_mass(DOCS, split_of)
uniq = np.unique(g)


def logodds_doc2(L, trans, scale, enter_mult, exit_mult):
    n = len(L)
    p_enter, p_exit, fam_p = trans
    pe = min(p_enter * enter_mult, 0.2)
    px = min(p_exit * exit_mult, 0.5)
    K = 5
    logB = np.concatenate([np.zeros((n, 1)), L * scale], 1)
    A = np.zeros((K, K))
    A[0, 0] = 1 - pe
    for k in range(4):
        A[0, k + 1] = pe * fam_p[k]
        A[k + 1, 0] = px
        A[k + 1, k + 1] = 1 - px
    logA = np.log(np.maximum(A, 1e-12))
    la = np.zeros((n, K)); lb = np.zeros((n, K))
    la[0] = np.log([0.96, .01, .01, .01, .01]) + logB[0]
    for i in range(1, n):
        m = la[i - 1][:, None] + logA
        mx = m.max(0)
        la[i] = logB[i] + mx + np.log(np.exp(m - mx).sum(0))
    for i in range(n - 2, -1, -1):
        m = logA + (logB[i + 1] + lb[i + 1])[None, :]
        mx = m.max(1)
        lb[i] = mx + np.log(np.exp(m - mx[:, None]).sum(1))
    lp = la + lb
    return np.clip(np.log(np.exp(lp[:, 1:] - lp[:, [0]]).sum(1) + 1e-30), -30, 30)


GRID = [
    dict(scale=1.0, em=1.0, xm=1.0),   # v6 reference
    dict(scale=0.9, em=0.5, xm=0.55),
    dict(scale=0.9, em=0.3, xm=0.55),
    dict(scale=0.9, em=0.5, xm=0.4),
    dict(scale=0.9, em=0.3, xm=0.4),
    dict(scale=0.8, em=0.5, xm=0.55),
    dict(scale=0.8, em=0.3, xm=0.4),
    dict(scale=1.0, em=0.5, xm=0.55),
    dict(scale=1.0, em=0.3, xm=0.4),
    dict(scale=0.9, em=0.2, xm=0.3),
    dict(scale=0.8, em=0.2, xm=0.3),
    dict(scale=0.9, em=0.1, xm=0.2),
]


def run(n_repeats=3, k=6):
    acc = {i: [] for i in range(len(GRID))}
    for rep in range(n_repeats):
        t0 = time.time()
        rng = np.random.default_rng(rep)
        perm = rng.permutation(uniq)
        fold_of = {gg_: i % k for i, gg_ in enumerate(perm)}
        fid = np.array([fold_of[gg_] for gg_ in g])
        docfold = np.array([fold_of[uniq[i]] for i in range(len(DOCS))])
        oofs = {i: np.zeros(len(y)) for i in range(len(GRID))}
        for f in range(k):
            te = np.where(fid == f)[0]
            fit_docs = [DOCS[i] for i in range(len(DOCS)) if docfold[i] != f]
            Tg, Tt, _ = emp_llr.fit_tables(fit_docs)
            tabs = argmax_llr.fit_match_tables(fit_docs)
            trans = fit_trans(fit_docs)
            # precompute L per doc once
            Ls = [doc_state_llrs(d, Tg, Tt, tabs) for d in DOCS]
            pos = 0
            for di, (d, L) in enumerate(zip(DOCS, Ls)):
                sl = slice(pos, pos + d["n"]); pos += d["n"]
                if docfold[di] != f:
                    continue
                for gi, cfg in enumerate(GRID):
                    oofs[gi][sl] = logodds_doc2(L, trans, cfg["scale"], cfg["em"], cfg["xm"])
        for gi in range(len(GRID)):
            acc[gi].append(tpr_at_fpr(oofs[gi], y))
        print(f"rep{rep} [{time.time()-t0:.0f}s] " +
              " ".join(f"g{gi}={acc[gi][-1]:.4f}" for gi in range(len(GRID))), flush=True)
    print("\n=== summary ===")
    for gi, cfg in enumerate(GRID):
        a = np.array(acc[gi])
        print(f"{cfg}: {a.mean():.4f} ± {a.std():.4f}")


if __name__ == "__main__":
    run()
