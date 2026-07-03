"""Experiment 7: transductive self-training with the unlabeled test set.

For each grouped fold: train stage-1 lgbm on the train-fold docs only,
pseudo-label the 1.39M-token TEST set (never touches held-out labeled docs),
keep confident tokens (smoothed p >= HI as 1, <= LO as 0, sample_weight W),
retrain on train-fold + pseudo, predict the held-out fold, smooth. Pooled OOF.
"""
import sys, time
import numpy as np
import warnings
warnings.filterwarnings("ignore")
from lab import load, load_trainval, smooth_doc, tpr_at_fpr
import lightgbm as lgb

X, y, g, names, doc_ids, doc_lens = load_trainval()
Xte, _, gte, _, te_ids, te_lens = load("test")
base = tpr_at_fpr(X[:, names.index("zmax_w22")], y)
print(f"train {X.shape} test {Xte.shape} baseline={base:.4f}", flush=True)

LGB = dict(objective="binary", learning_rate=0.05, num_leaves=31,
           min_child_samples=200, reg_lambda=5.0, feature_fraction=0.7,
           bagging_fraction=0.7, bagging_freq=1, n_estimators=300,
           verbosity=-1, n_jobs=-1)

HI, LO, W = 0.85, 0.15, 0.5
SMOOTH = 4


def run(n_repeats=3, k=6):
    uniq = np.unique(g)
    reps = []
    for rep in range(n_repeats):
        rng = np.random.default_rng(rep)
        perm = rng.permutation(uniq)
        fold_of = {gg: i % k for i, gg in enumerate(perm)}
        fid = np.array([fold_of[gg] for gg in g])
        oof = np.zeros(len(y))
        for f in range(k):
            t0 = time.time()
            trn = np.where(fid != f)[0]; te = np.where(fid == f)[0]
            m1 = lgb.LGBMClassifier(**LGB, random_state=0)
            m1.fit(X[trn], y[trn])
            pte_test = smooth_doc(m1.predict_proba(Xte)[:, 1], gte, SMOOTH)
            sel = (pte_test >= HI) | (pte_test <= LO)
            Xp = Xte[sel]; yp = (pte_test[sel] >= HI).astype(int)
            Xc = np.concatenate([X[trn], Xp])
            yc = np.concatenate([y[trn], yp])
            wc = np.concatenate([np.ones(len(trn)), np.full(len(Xp), W)])
            m2 = lgb.LGBMClassifier(**LGB, random_state=0)
            m2.fit(Xc, yc, sample_weight=wc)
            oof[te] = m2.predict_proba(X[te])[:, 1]
            print(f"  rep{rep} fold{f}: pseudo={sel.sum()} "
                  f"(pos {yp.mean():.2f}) [{time.time()-t0:.0f}s]", flush=True)
        oof = smooth_doc(oof, g, SMOOTH)
        r = (tpr_at_fpr(oof, y, 0.001), tpr_at_fpr(oof, y, 0.0005),
             tpr_at_fpr(oof, y, 0.002))
        print(f"rep{rep}: @0.1%={r[0]:.4f} @0.05%={r[1]:.4f} @0.2%={r[2]:.4f}",
              flush=True)
        reps.append(r)
    reps = np.array(reps)
    print(f"\nPSEUDO OOF @0.1% = {reps[:,0].mean():.4f} ± {reps[:,0].std():.4f} "
          f"(Δ{reps[:,0].mean()-base:+.4f})", flush=True)


if __name__ == "__main__":
    run()
