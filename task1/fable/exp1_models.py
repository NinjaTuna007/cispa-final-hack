"""Experiment 1: which learned fusion beats the zmax_w22 baseline, evaluated
by repeated grouped-document OOF pooled TPR@0.1%FPR (the real metric)."""
import sys, time
import numpy as np
from lab import load_trainval, repeated_oof, tpr_at_fpr, fmt, smooth_doc

X, y, g, names, doc_ids, doc_lens = load_trainval()
ncol = {n: i for i, n in enumerate(names)}
FPRS = (0.001, 0.0005, 0.002)
print(f"X={X.shape} docs={len(np.unique(g))} wm={y.mean():.1%}", flush=True)

base = tpr_at_fpr(X[:, ncol["zmax_w22"]], y)
print(f"BASELINE zmax_w22 pooled = {base:.4f}", flush=True)

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

Xd = X.astype(np.float64)


def lr_fp(C=0.3, cols=None):
    ci = [ncol[c] for c in cols] if cols else list(range(X.shape[1]))
    def fp(trn, te):
        sc = StandardScaler().fit(Xd[np.ix_(trn, ci)])
        clf = LogisticRegression(C=C, max_iter=2000)
        clf.fit(sc.transform(Xd[np.ix_(trn, ci)]), y[trn])
        return clf.decision_function(sc.transform(Xd[np.ix_(te, ci)]))
    return fp


def lgb_fp(**kw):
    params = dict(objective="binary", learning_rate=0.05, num_leaves=31,
                  min_child_samples=200, reg_lambda=5.0, feature_fraction=0.7,
                  bagging_fraction=0.7, bagging_freq=1, n_estimators=300,
                  verbosity=-1, n_jobs=-1)
    params.update(kw)
    def fp(trn, te):
        clf = lgb.LGBMClassifier(**params)
        clf.fit(X[trn], y[trn])
        return clf.predict_proba(X[te])[:, 1]
    return fp


def run(tag, fp, post=None, reps=4):
    t0 = time.time()
    r = repeated_oof(X, y, g, fp, n_repeats=reps, k=6, fprs=FPRS, post=post)
    print(f"{tag:36s} {fmt(r, base)}   [{time.time()-t0:.0f}s]", flush=True)
    return r


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"

    if which in ("all", "lr"):
        run("logreg C=0.3 ALL", lr_fp(0.3))
        run("logreg C=0.3 + smooth10",
            lr_fp(0.3), post=lambda s, gg: smooth_doc(s, gg, 10))

    if which in ("all", "gbm"):
        run("lgbm default-reg", lgb_fp())
        run("lgbm strong-reg", lgb_fp(num_leaves=15, min_child_samples=400,
                                      reg_lambda=20.0, n_estimators=400,
                                      learning_rate=0.03))
        r = run("lgbm default + smooth8", lgb_fp(),
                post=lambda s, gg: smooth_doc(s, gg, 8))

    if which in ("all", "ens"):
        def ens(trn, te):
            p1 = 1 / (1 + np.exp(-lr_fp(0.3)(trn, te)))
            p2 = lgb_fp()(trn, te)
            return 0.5 * p1 + 0.5 * p2
        run("ens lr+lgbm", ens)
        run("ens lr+lgbm + smooth8", ens,
            post=lambda s, gg: smooth_doc(s, gg, 8))
