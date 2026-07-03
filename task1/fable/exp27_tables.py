"""Experiment 27: table resolution + EM span re-assignment for the semi-Markov.
  A: v8 reference (U 12 bins)
  B: U_EDGES 20 uniform bins
  C: U_EDGES 16 bins, denser near u=1 (where gumbel mass concentrates)
  D: A + one EM pass: decode fit-docs with A-model, reassign spans by which
     state's summed LLR wins inside the span, refit tables, re-decode.
"""
import numpy as np, time
import warnings
warnings.filterwarnings("ignore")
from lab import load_trainval, tpr_at_fpr
import emp_llr, argmax_llr, kgw_llr
from emp_llr import spans_of
from exp22_hmm2 import doc_state_llrs
from exp24_semimarkov import fit_duration_trans, semimarkov_logodds

X, y, g, names, *_ = load_trainval()
DOCS = emp_llr.load_docs("train") + emp_llr.load_docs("validation")
split_of = {d["id"]: ("train" if d["id"].startswith("train") else "validation")
            for d in DOCS}
argmax_llr.attach_argmax(DOCS, split_of)
kgw_llr.attach_kgw_mass(DOCS, split_of)
uniq = np.unique(g)

U12 = np.linspace(0, 1, 13)
U20 = np.linspace(0, 1, 21)
U16 = np.concatenate([np.linspace(0, 0.7, 8, endpoint=False),
                      np.linspace(0.7, 1.0, 9)])


def set_u(edges):
    emp_llr.U_EDGES = edges
    emp_llr.NU = len(edges) - 1


def build_model(fit_docs):
    Tg, Tt, _ = emp_llr.fit_tables(fit_docs)
    tabs = argmax_llr.fit_match_tables(fit_docs)
    dur = fit_duration_trans(fit_docs)
    return Tg, Tt, tabs, dur


def decode(d, Tg, Tt, tabs, dur):
    L = doc_state_llrs(d, Tg, Tt, tabs)
    durs, dpmf, pe, fam_p = dur
    return semimarkov_logodds(L, durs, dpmf, pe, fam_p, 1.0, 0.5)


def em_refit(fit_docs, Tg, Tt, tabs):
    """Reassign each labeled span to argmax summed state-LLR, refit tables
    with that assignment (replaces crude-z assignment)."""
    assign = {}
    for d in fit_docs:
        L = doc_state_llrs(d, Tg, Tt, tabs)
        for (i, j) in spans_of(d["y"], 1):
            assign[(d["id"], i, j)] = int(np.argmax(L[i:j].sum(0)))
    # refit emp tables with fixed assignment
    from emp_llr import NP_, NU, U_EDGES, P_EDGES
    cg = np.ones((NP_, NU)) * 2.0; ct = np.ones((NP_, NU)) * 2.0
    for d in fit_docs:
        for (i, j) in spans_of(d["y"], 1):
            f = assign[(d["id"], i, j)]
            pb = d["pb"][i:j]
            if f == 0:
                m = d["mg"][i:j]
                ub = np.clip(np.searchsorted(U_EDGES, d["ug"][i:j][m], "right") - 1, 0, NU - 1)
                np.add.at(cg, (pb[m], ub), 1.0)
            elif f == 1:
                m = d["mt"][i:j]
                for key in ("ua", "ub"):
                    ub = np.clip(np.searchsorted(U_EDGES, d[key][i:j][m], "right") - 1, 0, NU - 1)
                    np.add.at(ct, (pb[m], ub), 0.5)
    def norm(c):
        return c / c.sum(1, keepdims=True) * NU
    Tg2 = norm(cg)
    Tt2 = np.clip(2.0 * norm(ct) - 1.0, 0.05, None)
    Tt2 = Tt2 / Tt2.mean(1, keepdims=True)
    return Tg2, Tt2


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
            te_docs = [(di, DOCS[di]) for di in range(len(DOCS)) if docfold[di] == f]
            models = {}
            for v, edges in (("A", U12), ("B", U20), ("C", U16)):
                set_u(edges)
                models[v] = build_model(fit_docs)
            set_u(U12)
            TgA, TtA, tabsA, durA = models["A"]
            Tg2, Tt2 = em_refit(fit_docs, TgA, TtA, tabsA)
            models["D"] = (Tg2, Tt2, tabsA, durA)
            starts = np.zeros(len(DOCS) + 1, int)
            for i, d in enumerate(DOCS):
                starts[i + 1] = starts[i] + d["n"]
            for v in "ABCD":
                set_u({"A": U12, "B": U20, "C": U16, "D": U12}[v])
                Tg_, Tt_, tabs_, dur_ = models[v]
                for di, d in te_docs:
                    oofs[v][starts[di]:starts[di + 1]] = decode(d, Tg_, Tt_, tabs_, dur_)
        for v in "ABCD":
            acc[v].append(tpr_at_fpr(oofs[v], y))
        print(f"rep{rep} [{time.time()-t0:.0f}s] " +
              " ".join(f"{v}={acc[v][-1]:.4f}" for v in "ABCD"), flush=True)
    print("\n=== summary ===")
    for v in "ABCD":
        a = np.array(acc[v])
        print(f"{v}: {a.mean():.4f} ± {a.std():.4f}")


if __name__ == "__main__":
    run()
