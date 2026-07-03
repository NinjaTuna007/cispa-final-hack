"""Experiment 22: HMM forward-backward over the CALIBRATED per-token LLR
channels, output log-odds (not saturated probs) as an extra GBM feature.

States: clean, gumbel, textseal, kgw, unigram. Emission LLR of each wm state
vs clean = that family's calibrated per-token LLR:
  gumbel  : emp u|p table LLR (masked novelty) + argmax-match LLR
  textseal: emp mixture LLR (masked) + argmax joint LLR
  kgw     : exact delta*g - logZ(S_g) LLR (masked dedup)
  unigram : exact S_u LLR
Transitions fitted on train-fold docs. Feature = clipped log-odds; evaluated
paired: GBM E-arm vs E-arm + [logodds, smooth4(logodds)].
"""
import numpy as np, time
import warnings
warnings.filterwarnings("ignore")
from lab import load_trainval, tpr_at_fpr, smooth_doc
import lightgbm as lgb
import emp_llr, argmax_llr, kgw_llr

X, y, g, names, *_ = load_trainval()
DOCS = emp_llr.load_docs("train") + emp_llr.load_docs("validation")
split_of = {d["id"]: ("train" if d["id"].startswith("train") else "validation")
            for d in DOCS}
argmax_llr.attach_argmax(DOCS, split_of)
kgw_llr.attach_kgw_mass(DOCS, split_of)
uniq = np.unique(g)

FAMS = ["gumbel", "textseal", "kgw", "unigram"]


def doc_state_llrs(d, Tg, Tt, tabs):
    """(n,4) uncentered LLR per wm state vs clean."""
    from emp_llr import U_EDGES, NU
    pb = d["pb"]
    ubg = np.clip(np.searchsorted(U_EDGES, d["ug"], "right") - 1, 0, NU - 1)
    uba = np.clip(np.searchsorted(U_EDGES, d["ua"], "right") - 1, 0, NU - 1)
    ubb = np.clip(np.searchsorted(U_EDGES, d["ub"], "right") - 1, 0, NU - 1)
    lg = np.where(d["mg"], np.log(np.maximum(Tg[pb, ubg], 1e-3)), 0.0)
    lr_t = 0.5 * Tt[pb, uba] + 0.5 * Tt[pb, ubb]
    lt = np.where(d["mt"], np.log(np.maximum(lr_t, 1e-3)), 0.0)
    # argmax channels
    g1, g0, T1, T0 = tabs
    F = d["am"]
    bit = F[:, 2] > 0.5
    amg = np.where(bit, np.log(g1[pb] / g0[pb]), np.log((1 - g1[pb]) / (1 - g0[pb])))
    ma = (F[:, 7] > 0.5).astype(int); mb = (F[:, 10] > 0.5).astype(int)
    amt = np.log(np.maximum(T1[pb, ma, mb], 1e-4) / np.maximum(T0[pb, ma, mb], 1e-4))
    lg = lg + np.where(d["mg"], amg, 0.0)
    lt = lt + np.where(d["mt"], amt, 0.0)
    # kgw / unigram exact
    Sg = d["Sg"]; ed = np.exp(1.5)
    lk = 1.5 * d["gk"] - np.log(1 + (ed - 1) * Sg)
    lk = np.where(d["mk"] & (Sg > 0.006), lk, 0.0)
    Su = d["Su"]; eu = np.exp(1.0)
    lu = 1.0 * d["gu"] - np.log(1 + (eu - 1) * Su)
    lu = np.where(Su > 0.006, lu, 0.0)
    return np.stack([lg, lt, lk, lu], 1)


def fit_trans(docs):
    n_span = 0; tot_clean = 0; lens = []
    fam_n = np.ones(4)
    for d in docs:
        tot_clean += int((d["y"] == 0).sum())
        for (i, j) in emp_llr.spans_of(d["y"], 1):
            n_span += 1; lens.append(j - i)
            zs = []
            m1 = d["mg"][i:j]; m2 = d["mt"][i:j]; mk = d["mk"][i:j]
            zs.append(((d["sg"][i:j][m1].mean() - 1) / np.sqrt(1 / max(m1.sum(), 1))) if m1.any() else -9)
            zs.append(((d["st"][i:j][m2].mean() - 1) / np.sqrt(.5 / max(m2.sum(), 1))) if m2.any() else -9)
            zs.append(((d["gk"][i:j][mk].mean() - .25) / np.sqrt(.1875 / max(mk.sum(), 1))) if mk.any() else -9)
            zs.append((d["gu"][i:j].mean() - .5) / np.sqrt(.25 / (j - i)))
            fam_n[int(np.argmax(zs))] += 1
    p_enter = min(n_span / max(tot_clean, 1), 0.1)
    p_exit = 1.0 / max(np.mean(lens), 20.0)
    fam_p = fam_n / fam_n.sum()
    return p_enter, p_exit, fam_p


def logodds_doc(d, Tg, Tt, tabs, trans, scale=1.0):
    L = doc_state_llrs(d, Tg, Tt, tabs) * scale
    n = len(L)
    p_enter, p_exit, fam_p = trans
    K = 5
    logB = np.concatenate([np.zeros((n, 1)), L], 1)
    A = np.zeros((K, K))
    A[0, 0] = 1 - p_enter
    for k in range(4):
        A[0, k + 1] = p_enter * fam_p[k]
        A[k + 1, 0] = p_exit
        A[k + 1, k + 1] = 1 - p_exit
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
    lo = np.log(np.exp(lp[:, 1:] - lp[:, [0]]).sum(1) + 1e-30)   # log odds wm/clean
    return np.clip(lo, -30, 30)


def bag_predict(Xtr, ytr, Xte, bags=3):
    ps = []
    LGB = dict(objective="binary", learning_rate=0.05, num_leaves=31,
               min_child_samples=200, reg_lambda=5.0, feature_fraction=0.7,
               bagging_fraction=0.7, bagging_freq=1, n_estimators=300,
               verbosity=-1, n_jobs=-1)
    for s in range(bags):
        p = dict(LGB); p["random_state"] = s
        clf = lgb.LGBMClassifier(**p)
        clf.fit(Xtr, ytr)
        ps.append(clf.predict_proba(Xte)[:, 1])
    return np.mean(ps, 0)


def run(n_repeats=3, k=6):
    accE, accH, accLO = [], [], []
    for rep in range(n_repeats):
        t0 = time.time()
        rng = np.random.default_rng(rep)
        perm = rng.permutation(uniq)
        fold_of = {gg_: i % k for i, gg_ in enumerate(perm)}
        fid = np.array([fold_of[gg_] for gg_ in g])
        docfold = np.array([fold_of[uniq[i]] for i in range(len(DOCS))])
        oofE = np.zeros(len(y)); oofH = np.zeros(len(y)); oofLO = np.zeros(len(y))
        for f in range(k):
            trn = np.where(fid != f)[0]; te = np.where(fid == f)[0]
            fit_docs = [DOCS[i] for i in range(len(DOCS)) if docfold[i] != f]
            Tg, Tt, kgw = emp_llr.fit_tables(fit_docs)
            Xe, _ = emp_llr.build_matrix(DOCS, Tg, Tt, kgw=kgw)
            tabs = argmax_llr.fit_match_tables(fit_docs)
            Xm, _ = argmax_llr.build_matrix(DOCS, tabs)
            Xk, _ = kgw_llr.build_matrix(DOCS)
            trans = fit_trans(fit_docs)
            lo = np.concatenate([logodds_doc(d, Tg, Tt, tabs, trans) for d in DOCS])
            lo_s = smooth_doc(lo, g, 4)
            XLO = np.stack([lo, lo_s], 1).astype(np.float32)
            XE = np.concatenate([X, Xe, Xm, Xk], 1)
            XH = np.concatenate([XE, XLO], 1)
            oofE[te] = bag_predict(XE[trn], y[trn], XE[te], bags=3)
            oofH[te] = bag_predict(XH[trn], y[trn], XH[te], bags=3)
            oofLO[te] = lo[te]
        accE.append(tpr_at_fpr(smooth_doc(oofE, g, 4), y))
        accH.append(tpr_at_fpr(smooth_doc(oofH, g, 4), y))
        accLO.append(tpr_at_fpr(oofLO, y))
        print(f"rep{rep} [{time.time()-t0:.0f}s] E={accE[-1]:.4f} "
              f"E+HMM={accH[-1]:.4f} (Δ{accH[-1]-accE[-1]:+.4f}) "
              f"HMM-logodds alone={accLO[-1]:.4f}", flush=True)
    print(f"\nE      : {np.mean(accE):.4f} ± {np.std(accE):.4f}")
    print(f"E+HMM  : {np.mean(accH):.4f} ± {np.std(accH):.4f}")
    print(f"HMM-alone: {np.mean(accLO):.4f} ± {np.std(accLO):.4f}")


if __name__ == "__main__":
    run()
