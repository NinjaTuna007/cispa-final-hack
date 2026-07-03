"""Experiment 10: median / rank-order filtering of the lgbm probability
(edge-preserving, matches the quantized-span contiguity prior) vs boxcar.
"""
import numpy as np, time
import warnings
warnings.filterwarnings("ignore")
from scipy.ndimage import median_filter, percentile_filter
from lab import load_trainval, repeated_oof, tpr_at_fpr, fmt, smooth_doc, doc_slices
import lightgbm as lgb

X, y, g, names, doc_ids, doc_lens = load_trainval()
base = tpr_at_fpr(X[:, names.index("zmax_w22")], y)
print(f"X={X.shape} baseline={base:.4f}", flush=True)
FPRS = (0.001, 0.0005, 0.002)

LGB = dict(objective="binary", learning_rate=0.05, num_leaves=31,
           min_child_samples=200, reg_lambda=5.0, feature_fraction=0.7,
           bagging_fraction=0.7, bagging_freq=1, n_estimators=300,
           verbosity=-1, n_jobs=-1, random_state=0)


def fp(trn, te):
    clf = lgb.LGBMClassifier(**LGB)
    clf.fit(X[trn], y[trn])
    return clf.predict_proba(X[te])[:, 1]


def filt_doc(scores, groups, fn):
    out = np.empty_like(scores, dtype=np.float64)
    for lo, hi in doc_slices(groups):
        out[lo:hi] = fn(scores[lo:hi].astype(np.float64))
    return out


def med(L):
    return lambda s, gg: filt_doc(s, gg, lambda x: median_filter(x, size=L, mode="nearest"))

def med_then_box(L, h):
    def post(s, gg):
        s = filt_doc(s, gg, lambda x: median_filter(x, size=L, mode="nearest"))
        return smooth_doc(s, gg, h)
    return post

def box_then_med(h, L):
    def post(s, gg):
        s = smooth_doc(s, gg, h)
        return filt_doc(s, gg, lambda x: median_filter(x, size=L, mode="nearest"))
    return post

def pct(L, q):
    return lambda s, gg: filt_doc(s, gg, lambda x: percentile_filter(x, q, size=L, mode="nearest"))


def run(tag, post, reps=4):
    t0 = time.time()
    r = repeated_oof(X, y, g, fp, n_repeats=reps, k=6, fprs=FPRS, post=post)
    print(f"{tag:34s} {fmt(r, base)}   [{time.time()-t0:.0f}s]", flush=True)


if __name__ == "__main__":
    run("box4 (ref)", lambda s, gg: smooth_doc(s, gg, 4))
    for L in (9, 13, 17, 21, 25):
        run(f"median{L}", med(L))
    run("median17 + box4", med_then_box(17, 4))
    run("box4 + median17", box_then_med(4, 17))
    run("median17 + box2", med_then_box(17, 2))
    run("pct17 q40", pct(17, 40))
    run("pct17 q60", pct(17, 60))
    run("avg(med17, box4)",
        lambda s, gg: 0.5 * med(17)(s, gg) + 0.5 * smooth_doc(s, gg, 4))
