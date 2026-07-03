"""Experiment 25: semi-Markov knobs — pe_mult, scale, family-specific durations."""
import numpy as np, time
import warnings
warnings.filterwarnings("ignore")
from lab import load_trainval, tpr_at_fpr
import emp_llr, argmax_llr, kgw_llr
from exp22_hmm2 import doc_state_llrs
from exp24_semimarkov import fit_duration_trans, semimarkov_logodds

X, y, g, names, *_ = load_trainval()
DOCS = emp_llr.load_docs("train") + emp_llr.load_docs("validation")
split_of = {d["id"]: ("train" if d["id"].startswith("train") else "validation")
            for d in DOCS}
argmax_llr.attach_argmax(DOCS, split_of)
kgw_llr.attach_kgw_mass(DOCS, split_of)
uniq = np.unique(g)

GRID = [
    dict(scale=1.0, pm=0.5),    # v8 reference
    dict(scale=1.0, pm=1.0),
    dict(scale=1.0, pm=0.25),
    dict(scale=1.1, pm=0.5),
    dict(scale=1.05, pm=0.5),
    dict(scale=1.0, pm=0.7),
]


def run(n_repeats=2, k=6):
    acc = {i: [] for i in range(len(GRID))}
    for rep in range(n_repeats):
        t0 = time.time()
        rng = np.random.default_rng(rep)
        perm = rng.permutation(uniq)
        fold_of = {gg_: i % k for i, gg_ in enumerate(perm)}
        docfold = np.array([fold_of[uniq[i]] for i in range(len(DOCS))])
        oofs = {i: np.zeros(len(y)) for i in range(len(GRID))}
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
                for gi, cfg in enumerate(GRID):
                    oofs[gi][sl] = semimarkov_logodds(L, durs, dpmf, pe, fam_p,
                                                      cfg["scale"], cfg["pm"])
        for gi in range(len(GRID)):
            acc[gi].append(tpr_at_fpr(oofs[gi], y))
        print(f"rep{rep} [{time.time()-t0:.0f}s] " +
              " ".join(f"g{gi}={acc[gi][-1]:.4f}" for gi in range(len(GRID))), flush=True)
        for gi in range(len(GRID)):
            np.save(f"exp25_oof_g{gi}.npy", oofs[gi])
    print("\n=== summary ===")
    for gi, cfg in enumerate(GRID):
        a = np.array(acc[gi])
        print(f"{cfg}: {a.mean():.4f} ± {a.std():.4f}")


if __name__ == "__main__":
    run()
