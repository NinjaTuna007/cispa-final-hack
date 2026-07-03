"""Experiment 11: final architecture candidates, head-to-head with shared fold
partitions (same repeats), so deltas are paired.

Candidates:
  A: lgbm bag3 -> post
  B: stacked 2-stage (stage2 feats = X + p1 + box4/10/25 + med17/med31 of p1) -> post
posts: box4, med17, med17+box2.
"""
import numpy as np, time
import warnings
warnings.filterwarnings("ignore")
from scipy.ndimage import median_filter
from lab import load_trainval, tpr_at_fpr, smooth_doc, doc_slices
import lightgbm as lgb

X, y, g, names, doc_ids, doc_lens = load_trainval()
base = tpr_at_fpr(X[:, names.index("zmax_w22")], y)
print(f"X={X.shape} baseline={base:.4f}", flush=True)

LGB = dict(objective="binary", learning_rate=0.05, num_leaves=31,
           min_child_samples=200, reg_lambda=5.0, feature_fraction=0.7,
           bagging_fraction=0.7, bagging_freq=1, n_estimators=300,
           verbosity=-1, n_jobs=-1)


def filt_doc(scores, groups, fn):
    out = np.empty_like(scores, dtype=np.float64)
    for lo, hi in doc_slices(groups):
        out[lo:hi] = fn(scores[lo:hi].astype(np.float64))
    return out

def med(s, gg, L):
    return filt_doc(s, gg, lambda x: median_filter(x, size=L, mode="nearest"))

POSTS = {
    "box4": lambda s, gg: smooth_doc(s, gg, 4),
    "med17": lambda s, gg: med(s, gg, 17),
    "med17box2": lambda s, gg: smooth_doc(med(s, gg, 17), gg, 2),
}


def s2feats(idx, p, gall):
    gg = gall[idx]
    return np.concatenate([
        X[idx], p[:, None],
        smooth_doc(p, gg, 4)[:, None],
        smooth_doc(p, gg, 10)[:, None],
        smooth_doc(p, gg, 25)[:, None],
        med(p, gg, 17)[:, None],
        med(p, gg, 31)[:, None],
    ], 1)


def bag_predict(Xtr, ytr, Xte, bags=3, **kw):
    ps = []
    for s in range(bags):
        p = dict(LGB); p.update(kw); p["random_state"] = s
        clf = lgb.LGBMClassifier(**p)
        clf.fit(Xtr, ytr)
        ps.append(clf.predict_proba(Xte)[:, 1])
    return np.mean(ps, 0)


def run(n_repeats=4, k=6):
    uniq = np.unique(g)
    accA = {p: [] for p in POSTS}
    accB = {p: [] for p in POSTS}
    for rep in range(n_repeats):
        t0 = time.time()
        rng = np.random.default_rng(rep)
        perm = rng.permutation(uniq)
        fold_of = {gg_: i % k for i, gg_ in enumerate(perm)}
        fid = np.array([fold_of[gg_] for gg_ in g])
        oofA = np.zeros(len(y)); oofB = np.zeros(len(y))
        for f in range(k):
            trn = np.where(fid != f)[0]; te = np.where(fid == f)[0]
            # A: bag3
            pA = bag_predict(X[trn], y[trn], X[te], bags=3)
            oofA[te] = pA
            # B: stacked — inner 4-fold stage-1 preds on trn
            gtrn = g[trn]
            u2 = np.unique(gtrn)
            r2 = np.random.default_rng(1000 + rep)
            perm2 = r2.permutation(u2)
            f2of = {gg_: i % 4 for i, gg_ in enumerate(perm2)}
            fid2 = np.array([f2of[gg_] for gg_ in gtrn])
            p_trn = np.zeros(len(trn))
            for f2 in range(4):
                itr = trn[fid2 != f2]; ite = trn[fid2 == f2]
                p_trn[fid2 == f2] = bag_predict(X[itr], y[itr], X[ite], bags=1)
            p_te = bag_predict(X[trn], y[trn], X[te], bags=1)
            X2tr = s2feats(trn, p_trn, g); X2te = s2feats(te, p_te, g)
            clf2 = lgb.LGBMClassifier(**LGB, random_state=7)
            clf2.fit(X2tr, y[trn])
            oofB[te] = clf2.predict_proba(X2te)[:, 1]
        for pname, post in POSTS.items():
            accA[pname].append(tpr_at_fpr(post(oofA, g), y))
            accB[pname].append(tpr_at_fpr(post(oofB, g), y))
        print(f"rep{rep} done [{time.time()-t0:.0f}s] " +
              " ".join(f"A/{p}={accA[p][-1]:.4f} B/{p}={accB[p][-1]:.4f}"
                       for p in POSTS), flush=True)
    print("\n=== summary (mean ± std over repeats) ===")
    for tag, acc in (("A bag3", accA), ("B stacked", accB)):
        for p in POSTS:
            v = np.array(acc[p])
            print(f"{tag:10s} + {p:10s}: {v.mean():.4f} ± {v.std():.4f}  (Δ{v.mean()-base:+.4f})",
                  flush=True)


if __name__ == "__main__":
    run()
