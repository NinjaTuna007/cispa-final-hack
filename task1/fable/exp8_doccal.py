"""Experiment 8: per-doc transductive calibration of the fused score.

The pooled 0.1%FPR threshold is global; per-doc score-distribution shifts move
clean tails across it. Test: s' = s - lambda * doc_quantile(s, q) for grids of
(q, lambda), applied to a fixed lgbm+smooth8 OOF (1 repeat, seed 0 folds).
Pure monotone-per-doc transform, fitted on nothing -> honest.
"""
import numpy as np
import warnings
warnings.filterwarnings("ignore")
from lab import load_trainval, smooth_doc, tpr_at_fpr, doc_slices
import lightgbm as lgb

X, y, g, names, doc_ids, doc_lens = load_trainval()
LGB = dict(objective="binary", learning_rate=0.05, num_leaves=31,
           min_child_samples=200, reg_lambda=5.0, feature_fraction=0.7,
           bagging_fraction=0.7, bagging_freq=1, n_estimators=300,
           verbosity=-1, n_jobs=-1, random_state=0)

# single-repeat OOF (folds fixed seed 0)
uniq = np.unique(g)
rng = np.random.default_rng(0)
perm = rng.permutation(uniq)
fold_of = {gg: i % 6 for i, gg in enumerate(perm)}
fid = np.array([fold_of[gg] for gg in g])
oof = np.zeros(len(y))
for f in range(6):
    trn = np.where(fid != f)[0]; te = np.where(fid == f)[0]
    m = lgb.LGBMClassifier(**LGB)
    m.fit(X[trn], y[trn])
    oof[te] = m.predict_proba(X[te])[:, 1]
oof = smooth_doc(oof, g, 8)
base = tpr_at_fpr(oof, y)
print(f"base lgbm+smooth8 single-rep OOF = {base:.4f}", flush=True)

sl = doc_slices(g)
for q in [0.1, 0.25, 0.5, 0.75]:
    for lam in [0.25, 0.5, 1.0]:
        s2 = oof.copy()
        for lo, hi in sl:
            s2[lo:hi] -= lam * np.quantile(oof[lo:hi], q)
        print(f"q={q} lam={lam}: {tpr_at_fpr(s2, y):.4f} (Δ{tpr_at_fpr(s2,y)-base:+.4f})",
              flush=True)

# rank-within-doc variant
s3 = oof.copy()
for lo, hi in sl:
    r = np.argsort(np.argsort(oof[lo:hi]))
    s3[lo:hi] = 0.7 * oof[lo:hi] + 0.3 * (r / max(hi - lo - 1, 1))
print(f"blend rank-in-doc 0.3: {tpr_at_fpr(s3, y):.4f} (Δ{tpr_at_fpr(s3,y)-base:+.4f})",
      flush=True)
