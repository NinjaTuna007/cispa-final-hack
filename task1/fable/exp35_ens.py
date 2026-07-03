"""Experiment 35: confirm E+D ensemble on rep0 (rep1 showed +0.0095)."""
import numpy as np, time
import warnings
warnings.filterwarnings("ignore")
from lab import load_trainval, tpr_at_fpr
import emp_llr, argmax_llr, kgw_llr
from exp24_semimarkov import fit_duration_trans, semimarkov_logodds
from exp28_joint import fit_joint
from exp30_graded import fit_dgap, fit_u_fine, doc_L_variant
from exp31_refractory import semimarkov_logodds_gap

X, y, g, names, *_ = load_trainval()
DOCS = emp_llr.load_docs("train") + emp_llr.load_docs("validation")
split_of = {d["id"]: ("train" if d["id"].startswith("train") else "validation")
            for d in DOCS}
argmax_llr.attach_argmax(DOCS, split_of)
kgw_llr.attach_kgw_mass(DOCS, split_of)
uniq = np.unique(g)

for rep in (0, 2):
    t0 = time.time()
    rng = np.random.default_rng(rep)
    perm = rng.permutation(uniq)
    fold_of = {gg_: i % 6 for i, gg_ in enumerate(perm)}
    docfold = np.array([fold_of[uniq[i]] for i in range(len(DOCS))])
    starts = np.zeros(len(DOCS) + 1, int)
    for i, d in enumerate(DOCS):
        starts[i + 1] = starts[i] + d["n"]
    oofA = np.zeros(len(y)); oofENS = np.zeros(len(y))
    for fo in range(6):
        fit_docs = [DOCS[i] for i in range(len(DOCS)) if docfold[i] != fo]
        Tg, Tt, _ = emp_llr.fit_tables(fit_docs)
        tabs = argmax_llr.fit_match_tables(fit_docs)
        JL = fit_joint(fit_docs)
        DG = fit_dgap(fit_docs)
        UF = fit_u_fine(fit_docs)
        durs, dpmf, pe, fam_p = fit_duration_trans(fit_docs)
        base = (Tg, Tt, tabs)
        for di in range(len(DOCS)):
            if docfold[di] != fo:
                continue
            d = DOCS[di]
            sl = slice(starts[di], starts[di + 1])
            L_A = doc_L_variant(d, base, None, None, JL)
            L_E = doc_L_variant(d, base, None, UF, JL)
            L_D = doc_L_variant(d, base, DG, UF, None)
            oofA[sl] = semimarkov_logodds(L_A, durs, dpmf, pe, fam_p, 1.0, 0.5)
            lo_E = semimarkov_logodds_gap(L_E, durs, dpmf, pe, fam_p, 1.0, 0.5, 6)
            lo_D = semimarkov_logodds(L_D, durs, dpmf, pe, fam_p, 1.0, 0.5)
            oofENS[sl] = 0.5 * (lo_E + lo_D)
    print(f"rep{rep} [{time.time()-t0:.0f}s] A={tpr_at_fpr(oofA,y):.4f} "
          f"ENS={tpr_at_fpr(oofENS,y):.4f}", flush=True)
