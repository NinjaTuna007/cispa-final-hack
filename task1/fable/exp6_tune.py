"""Experiment 6: tune the winning shape — lgbm + within-doc smoothing.

Variants: smoothing half-widths, logit-space smoothing, multi-width max/mean,
lgbm+logreg ensembles, and a stacked second stage (features + smoothed stage-1
probs -> lgbm round 2). All under repeated grouped OOF.
"""
import sys, time
import numpy as np
from lab import load_trainval, repeated_oof, tpr_at_fpr, fmt, smooth_doc, doc_slices

import warnings
warnings.filterwarnings("ignore")

X, y, g, names, doc_ids, doc_lens = load_trainval()
ncol = {n: i for i, n in enumerate(names)}
FPRS = (0.001, 0.0005, 0.002)
base = tpr_at_fpr(X[:, ncol["zmax_w22"]], y)
print(f"X={X.shape} baseline={base:.4f}", flush=True)

import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

LGB = dict(objective="binary", learning_rate=0.05, num_leaves=31,
           min_child_samples=200, reg_lambda=5.0, feature_fraction=0.7,
           bagging_fraction=0.7, bagging_freq=1, n_estimators=300,
           verbosity=-1, n_jobs=-1)


def lgb_fp(seed=0, **kw):
    p = dict(LGB); p.update(kw); p["random_state"] = seed
    def fp(trn, te):
        clf = lgb.LGBMClassifier(**p)
        clf.fit(X[trn], y[trn])
        return clf.predict_proba(X[te])[:, 1]
    return fp


def run(tag, fp, post=None, reps=4):
    t0 = time.time()
    r = repeated_oof(X, y, g, fp, n_repeats=reps, k=6, fprs=FPRS, post=post)
    print(f"{tag:40s} {fmt(r, base)}   [{time.time()-t0:.0f}s]", flush=True)
    return r


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"

    if which in ("all", "smooth"):
        for hw in [4, 6, 8, 12, 16, 24]:
            run(f"lgbm + smooth{hw}", lgb_fp(),
                post=lambda s, gg, h=hw: smooth_doc(s, gg, h))
        run("lgbm + logit-smooth8", lgb_fp(),
            post=lambda s, gg: smooth_doc(logit(s), gg, 8))
        run("lgbm + mean(sm4,sm8,sm16)", lgb_fp(),
            post=lambda s, gg: (smooth_doc(s, gg, 4) + smooth_doc(s, gg, 8)
                                + smooth_doc(s, gg, 16)) / 3)

    if which in ("all", "bag"):
        def bag_fp(trn, te):
            ps = [lgb_fp(seed=s)(trn, te) for s in range(3)]
            return np.mean(ps, 0)
        run("lgbm bag3 + smooth8", bag_fp,
            post=lambda s, gg: smooth_doc(s, gg, 8))

    if which in ("all", "stack"):
        def stack_fp(trn, te):
            # stage 1 (fit on trn, predict both trn (via inner CV) and te)
            # inner 4-fold on trn docs for unbiased stage-1 trn preds
            gtrn = g[trn]
            uniq = np.unique(gtrn)
            rng = np.random.default_rng(1234)
            perm = rng.permutation(uniq)
            fold_of = {gg_: i % 4 for i, gg_ in enumerate(perm)}
            fid = np.array([fold_of[gg_] for gg_ in gtrn])
            p_trn = np.zeros(len(trn))
            for f in range(4):
                inner_te = trn[fid == f]; inner_tr = trn[fid != f]
                clf = lgb.LGBMClassifier(**LGB)
                clf.fit(X[inner_tr], y[inner_tr])
                p_trn[fid == f] = clf.predict_proba(X[inner_te])[:, 1]
            clf_full = lgb.LGBMClassifier(**LGB)
            clf_full.fit(X[trn], y[trn])
            p_te = clf_full.predict_proba(X[te])[:, 1]
            # stage 2 features: original + multi-width smoothed stage-1
            def s2feats(idx, p):
                gg = g[idx]
                cols = [X[idx],
                        p[:, None],
                        smooth_doc(p, gg, 4)[:, None],
                        smooth_doc(p, gg, 10)[:, None],
                        smooth_doc(p, gg, 25)[:, None]]
                return np.concatenate(cols, 1)
            X2tr = s2feats(trn, p_trn); X2te = s2feats(te, p_te)
            clf2 = lgb.LGBMClassifier(**LGB)
            clf2.fit(X2tr, y[trn])
            return clf2.predict_proba(X2te)[:, 1]
        run("stacked 2-stage", stack_fp, reps=3)
        run("stacked 2-stage + smooth6", stack_fp, reps=3,
            post=lambda s, gg: smooth_doc(s, gg, 6))
