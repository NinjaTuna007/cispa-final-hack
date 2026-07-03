"""Experiment 13: does adding the empirically-calibrated LLR z-features
(fitted per fold) to the 67-col GBM improve paired grouped OOF?

Arms (same partitions, paired):
  A: lgbm(67) + post
  C: lgbm(67 + emp-LLR feats) + post     [tables fitted on train-fold docs only]
posts: box4, med17box2.
"""
import numpy as np, time
import warnings
warnings.filterwarnings("ignore")
from scipy.ndimage import median_filter
from lab import load_trainval, tpr_at_fpr, smooth_doc, doc_slices
import lightgbm as lgb
import emp_llr

X, y, g, names, doc_ids, doc_lens = load_trainval()
base = tpr_at_fpr(X[:, names.index("zmax_w22")], y)
print(f"X={X.shape} baseline={base:.4f}", flush=True)

print("loading docs for emp-LLR...", flush=True)
DOCS = emp_llr.load_docs("train") + emp_llr.load_docs("validation")
# doc index in DOCS == group order (train groups 0..89, val +100000 sorted after)
uniq = np.unique(g)
assert len(DOCS) == len(uniq)
sl = doc_slices(g)
ydocs = np.concatenate([d["y"] for d in DOCS])
assert (ydocs == y).all(), "doc order mismatch"

LGB = dict(objective="binary", learning_rate=0.05, num_leaves=31,
           min_child_samples=200, reg_lambda=5.0, feature_fraction=0.7,
           bagging_fraction=0.7, bagging_freq=1, n_estimators=300,
           verbosity=-1, n_jobs=-1)


def filt_doc(scores, groups, fn):
    out = np.empty_like(scores, dtype=np.float64)
    for lo, hi in doc_slices(groups):
        out[lo:hi] = fn(scores[lo:hi].astype(np.float64))
    return out

POSTS = {
    "box4": lambda s, gg: smooth_doc(s, gg, 4),
    "med17box2": lambda s, gg: smooth_doc(
        filt_doc(s, gg, lambda x: median_filter(x, size=17, mode="nearest")), gg, 2),
}


def bag_predict(Xtr, ytr, Xte, bags=3):
    ps = []
    for s in range(bags):
        p = dict(LGB); p["random_state"] = s
        clf = lgb.LGBMClassifier(**p)
        clf.fit(Xtr, ytr)
        ps.append(clf.predict_proba(Xte)[:, 1])
    return np.mean(ps, 0)


def run(n_repeats=4, k=6):
    accA = {p: [] for p in POSTS}; accC = {p: [] for p in POSTS}
    for rep in range(n_repeats):
        t0 = time.time()
        rng = np.random.default_rng(rep)
        perm = rng.permutation(uniq)
        fold_of = {gg_: i % k for i, gg_ in enumerate(perm)}
        fid = np.array([fold_of[gg_] for gg_ in g])
        docfold = np.array([fold_of[uniq[i]] for i in range(len(DOCS))])
        oofA = np.zeros(len(y)); oofC = np.zeros(len(y))
        for f in range(k):
            trn = np.where(fid != f)[0]; te = np.where(fid == f)[0]
            oofA[te] = bag_predict(X[trn], y[trn], X[te], bags=3)
            # emp features with fold-fitted tables
            fit_docs = [DOCS[i] for i in range(len(DOCS)) if docfold[i] != f]
            Tg, Tt, kgw = emp_llr.fit_tables(fit_docs)
            Xe, cols = emp_llr.build_matrix(DOCS, Tg, Tt, kgw=kgw)
            XC = np.concatenate([X, Xe], 1)
            oofC[te] = bag_predict(XC[trn], y[trn], XC[te], bags=3)
        for pname, post in POSTS.items():
            accA[pname].append(tpr_at_fpr(post(oofA, g), y))
            accC[pname].append(tpr_at_fpr(post(oofC, g), y))
        print(f"rep{rep} [{time.time()-t0:.0f}s] " +
              " ".join(f"A/{p}={accA[p][-1]:.4f} C/{p}={accC[p][-1]:.4f}"
                       for p in POSTS), flush=True)
    print("\n=== summary ===")
    for tag, acc in (("A 67", accA), ("C 67+emp", accC)):
        for p in POSTS:
            v = np.array(acc[p])
            print(f"{tag:10s} + {p:10s}: {v.mean():.4f} ± {v.std():.4f}", flush=True)


if __name__ == "__main__":
    run()
