"""Experiment 18: paired grouped OOF —
  E : X + emp + am(v2 with ranks) + kgw(theory)
  F : X + emp + am(v2) + kgw(empirical S-binned calib, fold-fitted)
Also uses the new argmax cache with rank columns (col1 = rank_g, col8 = rank_a@T1,
col11 = rank_b@T1) — argmax_llr gains rank-derived channels via extra raw cols.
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

# rank raw features (log1p rank), windowed later by GBM via raw cols only
def rank_cols(docs):
    rows = []
    for d in docs:
        F = d["am"]
        rg = np.log1p(np.maximum(F[:, 1], 0.0))
        ra = np.log1p(np.maximum(F[:, 8], 0.0))
        rb = np.log1p(np.maximum(F[:, 11], 0.0))
        rows.append(np.stack([rg, np.minimum(ra, rb)], 1).astype(np.float32))
    return np.concatenate(rows, 0)

XR = rank_cols(DOCS)
Xk_theory, _ = kgw_llr.build_matrix(DOCS)

LGB = dict(objective="binary", learning_rate=0.05, num_leaves=31,
           min_child_samples=200, reg_lambda=5.0, feature_fraction=0.7,
           bagging_fraction=0.7, bagging_freq=1, n_estimators=300,
           verbosity=-1, n_jobs=-1)


def bag_predict(Xtr, ytr, Xte, bags=3):
    ps = []
    for s in range(bags):
        p = dict(LGB); p["random_state"] = s
        clf = lgb.LGBMClassifier(**p)
        clf.fit(Xtr, ytr)
        ps.append(clf.predict_proba(Xte)[:, 1])
    return np.mean(ps, 0)


def run(n_repeats=4, k=6):
    accE, accF = [], []
    for rep in range(n_repeats):
        t0 = time.time()
        rng = np.random.default_rng(rep)
        perm = rng.permutation(uniq)
        fold_of = {gg_: i % k for i, gg_ in enumerate(perm)}
        fid = np.array([fold_of[gg_] for gg_ in g])
        docfold = np.array([fold_of[uniq[i]] for i in range(len(DOCS))])
        oofE = np.zeros(len(y)); oofF = np.zeros(len(y))
        for f in range(k):
            trn = np.where(fid != f)[0]; te = np.where(fid == f)[0]
            fit_docs = [DOCS[i] for i in range(len(DOCS)) if docfold[i] != f]
            Tg, Tt, kgw = emp_llr.fit_tables(fit_docs)
            Xe, _ = emp_llr.build_matrix(DOCS, Tg, Tt, kgw=kgw)
            tabs = argmax_llr.fit_match_tables(fit_docs)
            Xm, _ = argmax_llr.build_matrix(DOCS, tabs)
            calib = kgw_llr.fit_calib(fit_docs)
            Xk_emp, _ = kgw_llr.build_matrix(DOCS, calib=calib)
            XE = np.concatenate([X, Xe, Xm, XR, Xk_theory], 1)
            XF = np.concatenate([X, Xe, Xm, XR, Xk_emp], 1)
            oofE[te] = bag_predict(XE[trn], y[trn], XE[te], bags=3)
            oofF[te] = bag_predict(XF[trn], y[trn], XF[te], bags=3)
        accE.append(tpr_at_fpr(smooth_doc(oofE, g, 4), y))
        accF.append(tpr_at_fpr(smooth_doc(oofF, g, 4), y))
        print(f"rep{rep} [{time.time()-t0:.0f}s] E={accE[-1]:.4f} F={accF[-1]:.4f} "
              f"(Δ{accF[-1]-accE[-1]:+.4f})", flush=True)
        np.save("expF_oof_last.npy", oofF)
    print(f"\nE theory-kgw + ranks : {np.mean(accE):.4f} ± {np.std(accE):.4f}")
    print(f"F empcalib-kgw + ranks: {np.mean(accF):.4f} ± {np.std(accF):.4f}")
    print("(compare with exp15 E=0.3242±0.0131 — rank cols are the other delta)")


if __name__ == "__main__":
    run()
