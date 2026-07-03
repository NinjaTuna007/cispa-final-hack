"""fable fusion lab — shared utilities.

Loads the 45-feature matrices built by solution/fuse/build_features.py and
provides the metric + repeated grouped-document OOF evaluation.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np

SOL = Path(__file__).resolve().parent.parent / "solution"
FEAT = Path(__file__).resolve().parent / "feat"   # fable snapshot (67 cols)


def tpr_at_fpr(scores, labels, target_fpr: float = 0.001) -> float:
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    P = int((y == 1).sum()); N = int((y == 0).sum())
    if P == 0 or N == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    s = s[order]; y = y[order]
    tp = np.cumsum(y == 1); fp = np.cumsum(y == 0)
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    tpr = tp[last] / P; fpr = fp[last] / N
    ok = fpr <= target_fpr
    return float(tpr[ok].max()) if ok.any() else 0.0


def load(split):
    z = np.load(FEAT / f"features_{split}.npz", allow_pickle=True)
    names = [str(s) for s in z["feat_names"]]
    return (z["X"].astype(np.float32), z["y"].astype(np.int8),
            z["groups"].astype(np.int64), names,
            [str(d) for d in z["doc_ids"]], z["doc_lens"].astype(np.int64))


def load_trainval():
    Xtr, ytr, gtr, names, dtr, ltr = load("train")
    Xva, yva, gva, _, dva, lva = load("validation")
    X = np.concatenate([Xtr, Xva], 0)
    y = np.concatenate([ytr, yva]).astype(int)
    g = np.concatenate([gtr, gva + 100000])
    doc_ids = dtr + dva
    doc_lens = np.concatenate([ltr, lva])
    return X, y, g, names, doc_ids, doc_lens


def doc_slices(groups):
    """groups is per-token doc index, contiguous. Return list of (lo, hi)."""
    change = np.nonzero(np.diff(groups))[0] + 1
    bounds = np.r_[0, change, len(groups)]
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


def smooth_doc(scores, groups, half):
    """Centered moving average within each doc."""
    out = np.empty_like(scores, dtype=np.float64)
    for lo, hi in doc_slices(groups):
        s = scores[lo:hi].astype(np.float64)
        n = len(s)
        cs = np.concatenate([[0.0], np.cumsum(s)])
        idx = np.arange(n)
        a = np.maximum(0, idx - half); b = np.minimum(n, idx + half + 1)
        out[lo:hi] = (cs[b] - cs[a]) / (b - a)
    return out


def repeated_oof(X, y, groups, fit_predict, n_repeats=5, k=6, fprs=(0.001,),
                 post=None, seed0=0):
    """fit_predict(trn_idx, te_idx) -> scores for te. post(oof, groups)->oof.
    Returns dict fpr -> (mean, std, per-repeat list); also stores last oof."""
    uniq = np.unique(groups)
    res = {f: [] for f in fprs}
    last = None
    for rep in range(n_repeats):
        rng = np.random.default_rng(seed0 + rep)
        perm = rng.permutation(uniq)
        fold_of = {gg: i % k for i, gg in enumerate(perm)}
        foldid = np.array([fold_of[gg] for gg in groups])
        oof = np.zeros(len(y), dtype=np.float64)
        for fdx in range(k):
            te = np.where(foldid == fdx)[0]
            trn = np.where(foldid != fdx)[0]
            oof[te] = fit_predict(trn, te)
        if post is not None:
            oof = post(oof, groups)
        last = oof
        for f in fprs:
            res[f].append(tpr_at_fpr(oof, y, f))
    out = {f: (float(np.mean(v)), float(np.std(v)), v) for f, v in res.items()}
    out["oof"] = last
    return out


def fmt(res, base=None):
    m, s, _ = res[0.001]
    d = f"  Δ{m - base:+.4f}" if base is not None else ""
    extra = "".join(f"  @{f * 100:.2f}%={res[f][0]:.4f}" for f in res if f not in (0.001, "oof"))
    return f"{m:.4f} ± {s:.4f}{d}{extra}"
