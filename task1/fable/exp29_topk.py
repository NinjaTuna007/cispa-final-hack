"""Experiment 29 (S_g top-K comparison, joint-table emissions both arms)
ORIG: Experiment 28: joint (mg_T10, mg_T09, mg_T12) gumbel argmax table (8 cells
per p-bin) instead of the single T10 bit — proper joint likelihood, replaces
the naively-damped exp26-C. Paired vs v8 reference (2 reps)."""
import numpy as np, time
import warnings
warnings.filterwarnings("ignore")
from lab import load_trainval, tpr_at_fpr
import emp_llr, argmax_llr, kgw_llr
from emp_llr import spans_of, NP_
from exp22_hmm2 import doc_state_llrs
from exp24_semimarkov import fit_duration_trans, semimarkov_logodds

X, y, g, names, *_ = load_trainval()
DOCS = emp_llr.load_docs("train") + emp_llr.load_docs("validation")
split_of = {d["id"]: ("train" if d["id"].startswith("train") else "validation")
            for d in DOCS}
argmax_llr.attach_argmax(DOCS, split_of)
import os
kgw_llr.attach_kgw_mass(DOCS, split_of)          # current env dir (top-64 default)
# stash top-64 fields, then load top-24 into separate keys
for d in DOCS:
    d["Sg64"], d["Su64"] = d["Sg"], d["Su"]
_kc = kgw_llr.KC
kgw_llr.KC = kgw_llr.HERE / "kgw_cache_v1"
kgw_llr.attach_kgw_mass(DOCS, split_of)
for d in DOCS:
    d["Sg24"], d["Su24"] = d["Sg"], d["Su"]
kgw_llr.KC = _kc
uniq = np.unique(g)


def cell(F):
    return ((F[:, 2] > .5).astype(int) * 4 + (F[:, 3] > .5).astype(int) * 2
            + (F[:, 5] > .5).astype(int))


def classify_span(d, i, j):
    m1 = d["mg"][i:j]; m2 = d["mt"][i:j]; mk = d["mk"][i:j]
    zs = [((d["sg"][i:j][m1].mean() - 1) / np.sqrt(1 / max(m1.sum(), 1))) if m1.any() else -9,
          ((d["st"][i:j][m2].mean() - 1) / np.sqrt(.5 / max(m2.sum(), 1))) if m2.any() else -9,
          ((d["gk"][i:j][mk].mean() - .25) / np.sqrt(.1875 / max(mk.sum(), 1))) if mk.any() else -9,
          (d["gu"][i:j].mean() - .5) / np.sqrt(.25 / (j - i))]
    return int(np.argmax(zs))


def fit_joint(docs):
    J1 = np.ones((NP_, 8)); J0 = np.ones((NP_, 8))
    for d in docs:
        pb = d["pb"]; c = cell(d["am"])
        m = (d["y"] == 0) & d["mg"]
        np.add.at(J0, (pb[m], c[m]), 1.0)
        for (i, j) in spans_of(d["y"], 1):
            if classify_span(d, i, j) != 0:
                continue
            m1 = d["mg"][i:j]
            sel = np.arange(i, j)[m1]
            np.add.at(J1, (pb[sel], c[sel]), 1.0)
    J1 = J1 / J1.sum(1, keepdims=True)
    J0 = J0 / J0.sum(1, keepdims=True)
    return np.log(np.maximum(J1, 1e-5) / np.maximum(J0, 1e-5))


def doc_L_joint(d, Tg, Tt, tabs, JL):
    """replace the single-bit argmax gumbel term with the joint-table LLR."""
    from emp_llr import U_EDGES, NU
    pb = d["pb"]
    ubg = np.clip(np.searchsorted(U_EDGES, d["ug"], "right") - 1, 0, NU - 1)
    uba = np.clip(np.searchsorted(U_EDGES, d["ua"], "right") - 1, 0, NU - 1)
    ubb = np.clip(np.searchsorted(U_EDGES, d["ub"], "right") - 1, 0, NU - 1)
    lg = np.where(d["mg"], np.log(np.maximum(Tg[pb, ubg], 1e-3)), 0.0)
    lr_t = 0.5 * Tt[pb, uba] + 0.5 * Tt[pb, ubb]
    lt = np.where(d["mt"], np.log(np.maximum(lr_t, 1e-3)), 0.0)
    g1, g0, T1, T0 = tabs
    F = d["am"]
    ma = (F[:, 7] > 0.5).astype(int); mb = (F[:, 10] > 0.5).astype(int)
    amt = np.log(np.maximum(T1[pb, ma, mb], 1e-4) / np.maximum(T0[pb, ma, mb], 1e-4))
    lg = lg + np.where(d["mg"], JL[pb, cell(F)], 0.0)
    lt = lt + np.where(d["mt"], amt, 0.0)
    Sg = d["Sg"]; ed = np.exp(1.5)
    lk = 1.5 * d["gk"] - np.log(1 + (ed - 1) * Sg)
    lk = np.where(d["mk"] & (Sg > 0.006), lk, 0.0)
    Su = d["Su"]; eu = np.exp(1.0)
    lu = 1.0 * d["gu"] - np.log(1 + (eu - 1) * Su)
    lu = np.where(Su > 0.006, lu, 0.0)
    return np.stack([lg, lt, lk, lu], 1)


def run(n_repeats=2, k=6):
    accA, accJ = [], []
    for rep in range(n_repeats):
        t0 = time.time()
        rng = np.random.default_rng(rep)
        perm = rng.permutation(uniq)
        fold_of = {gg_: i % k for i, gg_ in enumerate(perm)}
        docfold = np.array([fold_of[uniq[i]] for i in range(len(DOCS))])
        oofA = np.zeros(len(y)); oofJ = np.zeros(len(y))
        starts = np.zeros(len(DOCS) + 1, int)
        for i, d in enumerate(DOCS):
            starts[i + 1] = starts[i] + d["n"]
        for f in range(k):
            fit_docs = [DOCS[i] for i in range(len(DOCS)) if docfold[i] != f]
            Tg, Tt, _ = emp_llr.fit_tables(fit_docs)
            tabs = argmax_llr.fit_match_tables(fit_docs)
            JL = fit_joint(fit_docs)
            dur = fit_duration_trans(fit_docs)
            durs, dpmf, pe, fam_p = dur
            for di in range(len(DOCS)):
                if docfold[di] != f:
                    continue
                d = DOCS[di]
                d["Sg"], d["Su"] = d["Sg24"], d["Su24"]
                LA = doc_L_joint(d, Tg, Tt, tabs, JL)
                d["Sg"], d["Su"] = d["Sg64"], d["Su64"]
                LJ = doc_L_joint(d, Tg, Tt, tabs, JL)
                oofA[starts[di]:starts[di+1]] = semimarkov_logodds(LA, durs, dpmf, pe, fam_p, 1.0, 0.5)
                oofJ[starts[di]:starts[di+1]] = semimarkov_logodds(LJ, durs, dpmf, pe, fam_p, 1.0, 0.5)
        accA.append(tpr_at_fpr(oofA, y)); accJ.append(tpr_at_fpr(oofJ, y))
        print(f"rep{rep} [{time.time()-t0:.0f}s] A={accA[-1]:.4f} J={accJ[-1]:.4f} "
              f"(Δ{accJ[-1]-accA[-1]:+.4f})", flush=True)
    print(f"\nA: {np.mean(accA):.4f} ± {np.std(accA):.4f}")
    print(f"J: {np.mean(accJ):.4f} ± {np.std(accJ):.4f}")


if __name__ == "__main__":
    run()
