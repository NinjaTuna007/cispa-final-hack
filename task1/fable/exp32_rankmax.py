"""Experiment 32: per-family semi-Markov decodes + rank-max fusion.

Hypothesis: in the joint decoder, weak families (KGW: 60% span-level separable
vs 12% token detection) lose because they compete with the pooled clean tail of
the strong channels. Decode 4 single-family semi-Markovs, rank-normalize each
over the pooled OOF, fuse by max — each family spends its own FPR slice.

Arms: A = joint v9 (ref); R = rank-max of 4 single-family decodes;
      M = max of raw per-family log-odds (no rank);
      B = rank-max of (joint, kgw-only) — kgw rescue only.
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


def rankpct(x):
    o = np.argsort(np.argsort(x, kind="mergesort"), kind="mergesort")
    return o / max(1, len(x) - 1)


def run(n_repeats=2, k=6):
    acc = {v: [] for v in ("A", "R", "M", "B")}
    starts = np.zeros(len(DOCS) + 1, int)
    for i, d in enumerate(DOCS):
        starts[i + 1] = starts[i] + d["n"]
    for rep in range(n_repeats):
        t0 = time.time()
        rng = np.random.default_rng(rep)
        perm = rng.permutation(uniq)
        fold_of = {gg_: i % k for i, gg_ in enumerate(perm)}
        docfold = np.array([fold_of[uniq[i]] for i in range(len(DOCS))])
        oofA = np.zeros(len(y))
        oofF = np.zeros((len(y), 4))          # per-family log-odds
        for fo in range(k):
            fit_docs = [DOCS[i] for i in range(len(DOCS)) if docfold[i] != fo]
            Tg, Tt, _ = emp_llr.fit_tables(fit_docs)
            tabs = argmax_llr.fit_match_tables(fit_docs)
            JL = fit_joint(fit_docs)
            durs, dpmf, pe, fam_p = fit_duration_trans(fit_docs)
            eye = np.eye(4)
            for di in range(len(DOCS)):
                if docfold[di] != fo:
                    continue
                d = DOCS[di]
                L = doc_L_joint(d, Tg, Tt, tabs, JL)
                sl = slice(starts[di], starts[di + 1])
                oofA[sl] = semimarkov_logodds(L, durs, dpmf, pe, fam_p, 1.0, 0.5)
                for fam in range(4):
                    Lf = L * eye[fam][None, :]   # zero other channels
                    oofF[sl, fam] = semimarkov_logodds(
                        Lf, durs, dpmf, pe, eye[fam] * .97 + .01, 1.0, 0.5)
        RF = np.stack([rankpct(oofF[:, f_]) for f_ in range(4)], 1)
        oofR = RF.max(1)
        oofM = oofF.max(1)
        oofB = np.maximum(rankpct(oofA), RF[:, 2])
        for v, arr in (("A", oofA), ("R", oofR), ("M", oofM), ("B", oofB)):
            acc[v].append(tpr_at_fpr(arr, y))
            np.save(f"exp32_oof_{v}.npy", arr)
        np.save("exp32_oof_F.npy", oofF)
        print(f"rep{rep} [{time.time()-t0:.0f}s] " +
              " ".join(f"{v}={acc[v][-1]:.4f}" for v in ("A", "R", "M", "B")),
              flush=True)
    print("\n=== summary ===")
    for v in ("A", "R", "M", "B"):
        a = np.array(acc[v])
        print(f"{v}: {a.mean():.4f} ± {a.std():.4f}")


if __name__ == "__main__":
    run()
