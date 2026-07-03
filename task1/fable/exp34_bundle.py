"""Experiment 34: bundle the replicated micro-gains + KGW damp.

Arms:
  A = v9 reference (joint emissions, G=0)
  E = fine-u emissions (exp30-C) + refractory G6 (exp31)
  F = E + kgw channel damp 0.85 (theory overconfident: green 0.467 vs 0.505)
  H = E + kgw damp 0.70
"""
import numpy as np, time
import warnings
warnings.filterwarnings("ignore")
from lab import load_trainval, tpr_at_fpr
import emp_llr, argmax_llr, kgw_llr
from exp24_semimarkov import fit_duration_trans, semimarkov_logodds
from exp28_joint import fit_joint
from exp30_graded import fit_u_fine, doc_L_variant
from exp31_refractory import semimarkov_logodds_gap

X, y, g, names, *_ = load_trainval()
DOCS = emp_llr.load_docs("train") + emp_llr.load_docs("validation")
split_of = {d["id"]: ("train" if d["id"].startswith("train") else "validation")
            for d in DOCS}
argmax_llr.attach_argmax(DOCS, split_of)
kgw_llr.attach_kgw_mass(DOCS, split_of)
uniq = np.unique(g)

ARMS = ("A", "E", "F", "H")


def run(n_repeats=2, k=6):
    acc = {v: [] for v in ARMS}
    starts = np.zeros(len(DOCS) + 1, int)
    for i, d in enumerate(DOCS):
        starts[i + 1] = starts[i] + d["n"]
    for rep in range(n_repeats):
        t0 = time.time()
        rng = np.random.default_rng(rep)
        perm = rng.permutation(uniq)
        fold_of = {gg_: i % k for i, gg_ in enumerate(perm)}
        docfold = np.array([fold_of[uniq[i]] for i in range(len(DOCS))])
        oofs = {v: np.zeros(len(y)) for v in ARMS}
        for fo in range(k):
            fit_docs = [DOCS[i] for i in range(len(DOCS)) if docfold[i] != fo]
            Tg, Tt, _ = emp_llr.fit_tables(fit_docs)
            tabs = argmax_llr.fit_match_tables(fit_docs)
            JL = fit_joint(fit_docs)
            UF = fit_u_fine(fit_docs)
            durs, dpmf, pe, fam_p = fit_duration_trans(fit_docs)
            base = (Tg, Tt, tabs)
            for di in range(len(DOCS)):
                if docfold[di] != fo:
                    continue
                d = DOCS[di]
                sl = slice(starts[di], starts[di + 1])
                L_A = doc_L_variant(d, base, None, None, JL)
                L_C = doc_L_variant(d, base, None, UF, JL)
                oofs["A"][sl] = semimarkov_logodds(L_A, durs, dpmf, pe, fam_p,
                                                   1.0, 0.5)
                oofs["E"][sl] = semimarkov_logodds_gap(
                    L_C, durs, dpmf, pe, fam_p, 1.0, 0.5, 6)
                for v, damp in (("F", 0.85), ("H", 0.70)):
                    Ld = L_C.copy(); Ld[:, 2] *= damp
                    oofs[v][sl] = semimarkov_logodds_gap(
                        Ld, durs, dpmf, pe, fam_p, 1.0, 0.5, 6)
        for v in ARMS:
            acc[v].append(tpr_at_fpr(oofs[v], y))
            np.save(f"exp34_oof_{v}.npy", oofs[v])
        print(f"rep{rep} [{time.time()-t0:.0f}s] " +
              " ".join(f"{v}={acc[v][-1]:.4f}" for v in ARMS), flush=True)
    print("\n=== summary ===")
    for v in ARMS:
        a = np.array(acc[v])
        print(f"{v}: {a.mean():.4f} ± {a.std():.4f}")


if __name__ == "__main__":
    run()
