"""Experiment 30: emission upgrades for the semi-Markov —
  A: v9 reference (joint 3-temp bit table + 12 uniform u-bins)
  B: A + graded dgap tables (dgap-bin x p-bin) replacing the joint bit table
     for gumbel AND adding textseal dgap (min of key margins)
  C: A + width-normalized fine u-bins near 1 (edges [...0.917,0.96,0.99,1])
  D: B + C
Paired 2-rep grouped OOF.
"""
import numpy as np, time
import warnings
warnings.filterwarnings("ignore")
from lab import load_trainval, tpr_at_fpr
import emp_llr, argmax_llr, kgw_llr
from emp_llr import spans_of, NP_
from exp24_semimarkov import fit_duration_trans, semimarkov_logodds
from exp28_joint import fit_joint, doc_L_joint, classify_span, cell

X, y, g, names, *_ = load_trainval()
DOCS = emp_llr.load_docs("train") + emp_llr.load_docs("validation")
split_of = {d["id"]: ("train" if d["id"].startswith("train") else "validation")
            for d in DOCS}
argmax_llr.attach_argmax(DOCS, split_of)
kgw_llr.attach_kgw_mass(DOCS, split_of)
uniq = np.unique(g)

# dgap bins: 0 == exact match; then graded negatives (dgap stored <= 0)
DG_EDGES = np.array([-1e9, -50, -20, -8, -3, -1, -0.25, -1e-6, 1e9])
NDG = len(DG_EDGES) - 1

U_FINE = np.concatenate([np.linspace(0, 11/12, 12, endpoint=False),
                         np.array([11/12, 0.96, 0.99, 1.0 + 1e-9])])


def dgbin(v):
    return np.clip(np.searchsorted(DG_EDGES, v, "right") - 1, 0, NDG - 1)


def fit_dgap(docs):
    """(p-bin x dgap-bin) rates for gumbel (col0) and textseal (max of col6/9)."""
    out = {}
    for ch, colfn, maskkey, fam in (
            ("g", lambda F: F[:, 0], "mg", 0),
            ("t", lambda F: np.maximum(F[:, 6], F[:, 9]), "mt", 1)):
        C1 = np.ones((NP_, NDG)); C0 = np.ones((NP_, NDG))
        for d in docs:
            pb = d["pb"]; v = dgbin(colfn(d["am"].astype(np.float32)))
            m = (d["y"] == 0) & d[maskkey]
            np.add.at(C0, (pb[m], v[m]), 1.0)
            for (i, j) in spans_of(d["y"], 1):
                if classify_span(d, i, j) != fam:
                    continue
                mm = d[maskkey][i:j]
                sel = np.arange(i, j)[mm]
                np.add.at(C1, (pb[sel], v[sel]), 1.0)
        C1 = C1 / C1.sum(1, keepdims=True)
        C0 = C0 / C0.sum(1, keepdims=True)
        out[ch] = np.log(np.maximum(C1, 1e-5) / np.maximum(C0, 1e-5))
    return out


def fit_u_fine(docs, zmin=2.0):
    """u|p tables with width-normalized densities on U_FINE edges."""
    NUF = len(U_FINE) - 1
    widths = np.diff(U_FINE)
    cg = np.ones((NP_, NUF)) * 0.5; ct = np.ones((NP_, NUF)) * 0.5
    for d in docs:
        for (i, j) in spans_of(d["y"], 1):
            f = classify_span(d, i, j)
            pb = d["pb"][i:j]
            if f == 0:
                m = d["mg"][i:j]
                ub = np.clip(np.searchsorted(U_FINE, d["ug"][i:j][m], "right") - 1, 0, NUF - 1)
                np.add.at(cg, (pb[m], ub), 1.0)
            elif f == 1:
                m = d["mt"][i:j]
                for key in ("ua", "ub"):
                    ub = np.clip(np.searchsorted(U_FINE, d[key][i:j][m], "right") - 1, 0, NUF - 1)
                    np.add.at(ct, (pb[m], ub), 0.5)
    def dens(c):
        p = c / c.sum(1, keepdims=True)          # probability per bin
        return p / widths[None, :]               # density (uniform null = 1)
    Tg = dens(cg)
    gmarg = dens(ct)
    Tt = np.clip(2.0 * gmarg - 1.0, 0.05, None)
    # renormalize textseal to integrate to 1: sum(Tt*width)=1
    Tt = Tt / (Tt * widths[None, :]).sum(1, keepdims=True)
    return Tg, Tt


def doc_L_variant(d, base_tabs, use_dgap=None, ufine=None, JL=None):
    """Rebuild the 4-channel L with options."""
    Tg, Tt, tabs = base_tabs
    if ufine is not None:
        TgF, TtF = ufine
        NUF = len(U_FINE) - 1
        pb = d["pb"]
        ubg = np.clip(np.searchsorted(U_FINE, d["ug"], "right") - 1, 0, NUF - 1)
        uba = np.clip(np.searchsorted(U_FINE, d["ua"], "right") - 1, 0, NUF - 1)
        ubb = np.clip(np.searchsorted(U_FINE, d["ub"], "right") - 1, 0, NUF - 1)
        lg = np.where(d["mg"], np.log(np.maximum(TgF[pb, ubg], 1e-3)), 0.0)
        lr_t = 0.5 * TtF[pb, uba] + 0.5 * TtF[pb, ubb]
        lt = np.where(d["mt"], np.log(np.maximum(lr_t, 1e-3)), 0.0)
    else:
        from emp_llr import U_EDGES, NU
        pb = d["pb"]
        ubg = np.clip(np.searchsorted(U_EDGES, d["ug"], "right") - 1, 0, NU - 1)
        uba = np.clip(np.searchsorted(U_EDGES, d["ua"], "right") - 1, 0, NU - 1)
        ubb = np.clip(np.searchsorted(U_EDGES, d["ub"], "right") - 1, 0, NU - 1)
        lg = np.where(d["mg"], np.log(np.maximum(Tg[pb, ubg], 1e-3)), 0.0)
        lr_t = 0.5 * Tt[pb, uba] + 0.5 * Tt[pb, ubb]
        lt = np.where(d["mt"], np.log(np.maximum(lr_t, 1e-3)), 0.0)
    F = d["am"].astype(np.float32)
    if use_dgap is not None:
        lg = lg + np.where(d["mg"], use_dgap["g"][pb, dgbin(F[:, 0])], 0.0)
        lt = lt + np.where(d["mt"], use_dgap["t"][pb, dgbin(np.maximum(F[:, 6], F[:, 9]))], 0.0)
    else:
        # joint bit table for gumbel + pair table for ts (v9 emissions)
        g1, g0, T1, T0 = tabs
        ma = (F[:, 7] > 0.5).astype(int); mb = (F[:, 10] > 0.5).astype(int)
        amt = np.log(np.maximum(T1[pb, ma, mb], 1e-4) / np.maximum(T0[pb, ma, mb], 1e-4))
        lg = lg + np.where(d["mg"], JL[pb, cell(F)], 0.0)
        lt = lt + np.where(d["mt"], amt, 0.0)
    Sg = d["Sg"]; ed = np.exp(1.5)
    lk = np.where(d["mk"] & (Sg > 0.006), 1.5 * d["gk"] - np.log(1 + (ed - 1) * Sg), 0.0)
    Su = d["Su"]; eu = np.exp(1.0)
    lu = np.where(Su > 0.006, 1.0 * d["gu"] - np.log(1 + (eu - 1) * Su), 0.0)
    return np.stack([lg, lt, lk, lu], 1)


def run(n_repeats=2, k=6):
    acc = {v: [] for v in "ABCD"}
    starts = np.zeros(len(DOCS) + 1, int)
    for i, d in enumerate(DOCS):
        starts[i + 1] = starts[i] + d["n"]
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
            JL = fit_joint(fit_docs)
            DG = fit_dgap(fit_docs)
            UF = fit_u_fine(fit_docs)
            durs, dpmf, pe, fam_p = fit_duration_trans(fit_docs)
            base = (Tg, Tt, tabs)
            for di in range(len(DOCS)):
                if docfold[di] != f:
                    continue
                d = DOCS[di]
                Ls = {
                    "A": doc_L_variant(d, base, None, None, JL),
                    "B": doc_L_variant(d, base, DG, None, None),
                    "C": doc_L_variant(d, base, None, UF, JL),
                    "D": doc_L_variant(d, base, DG, UF, None),
                }
                for v, L in Ls.items():
                    oofs[v][starts[di]:starts[di+1]] = semimarkov_logodds(
                        L, durs, dpmf, pe, fam_p, 1.0, 0.5)
        for v in "ABCD":
            acc[v].append(tpr_at_fpr(oofs[v], y))
            np.save(f"exp30_oof_{v}.npy", oofs[v])
        print(f"rep{rep} [{time.time()-t0:.0f}s] " +
              " ".join(f"{v}={acc[v][-1]:.4f}" for v in "ABCD"), flush=True)
    print("\n=== summary ===")
    for v in "ABCD":
        a = np.array(acc[v])
        print(f"{v}: {a.mean():.4f} ± {a.std():.4f}")


if __name__ == "__main__":
    run()
