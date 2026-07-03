"""Experiment 23: HMM log-odds (exp22) — post-processing + rank-blends.

Computes oofLO per repeat EXACTLY as exp22_hmm2.run does (same partitions:
rng=default_rng(rep), perm over uniq groups, fold i%6; tables + transitions
fitted on train-fold docs only), for 4 repeats to pair with exp20/21 OOFs.

1. Post-processing sweep on oofLO: raw, smooth_doc half 2/4, median 9/17.
2. Paired rank-blends: HMM with the lgbm E-arm (exp20_oofs.npz) and with the
   best TCN OOFs (exp21_oofs.npz if present, else exp20 tcn) at
   w(other) in {0.05, 0.1, 0.2}.
Saves exp23_hmm_oofs.npz (per-repeat raw oofLO).
"""
import os, time
import numpy as np
import warnings
warnings.filterwarnings("ignore")
from scipy.ndimage import median_filter

from lab import load_trainval, tpr_at_fpr, smooth_doc, doc_slices
import emp_llr, argmax_llr, kgw_llr
from exp22_hmm2 import doc_state_llrs, fit_trans, logodds_doc
from exp3_cnn import _rankpct

FPRS = (0.001, 0.0005, 0.002)
HMM_REF = 0.4292


def median_doc(scores, groups, size):
    out = np.empty_like(scores, dtype=np.float64)
    for lo, hi in doc_slices(groups):
        out[lo:hi] = median_filter(scores[lo:hi].astype(np.float64),
                                   size=size, mode="nearest")
    return out


def compute_hmm_oofs(n_repeats=4, k=6):
    if os.path.exists("exp23_hmm_oofs.npz"):
        z = np.load("exp23_hmm_oofs.npz")
        if z["lo"].shape[0] >= n_repeats:
            print("loaded cached exp23_hmm_oofs.npz", flush=True)
            return list(z["lo"][:n_repeats])
    X, y, g, names, *_ = load_trainval()
    DOCS = emp_llr.load_docs("train") + emp_llr.load_docs("validation")
    split_of = {d["id"]: ("train" if d["id"].startswith("train") else "validation")
                for d in DOCS}
    argmax_llr.attach_argmax(DOCS, split_of)
    kgw_llr.attach_kgw_mass(DOCS, split_of)
    uniq = np.unique(g)
    oofs = []
    for rep in range(n_repeats):
        t0 = time.time()
        rng = np.random.default_rng(rep)
        perm = rng.permutation(uniq)
        fold_of = {gg: i % k for i, gg in enumerate(perm)}
        fid = np.array([fold_of[gg] for gg in g])
        docfold = np.array([fold_of[uniq[i]] for i in range(len(DOCS))])
        oofLO = np.zeros(len(y))
        for f in range(k):
            te = np.where(fid == f)[0]
            fit_docs = [DOCS[i] for i in range(len(DOCS)) if docfold[i] != f]
            Tg, Tt, _ = emp_llr.fit_tables(fit_docs)
            tabs = argmax_llr.fit_match_tables(fit_docs)
            trans = fit_trans(fit_docs)
            lo = np.concatenate([logodds_doc(d, Tg, Tt, tabs, trans) for d in DOCS])
            oofLO[te] = lo[te]
        oofs.append(oofLO)
        print(f"rep{rep} [{time.time()-t0:.0f}s] HMM raw={tpr_at_fpr(oofLO, y):.4f}",
              flush=True)
    np.savez_compressed("exp23_hmm_oofs.npz", lo=np.stack(oofs))
    return oofs


def summ_line(tag, oofs, y, post):
    rows = {fp: [] for fp in FPRS}
    for o in oofs:
        s = post(o) if post else o
        for fp in FPRS:
            rows[fp].append(tpr_at_fpr(s, y, fp))
    m = float(np.mean(rows[0.001])); sd = float(np.std(rows[0.001]))
    print(f"  {tag:14s} @0.1%={m:.4f} ± {sd:.4f}  "
          f"@0.05%={np.mean(rows[0.0005]):.4f}  @0.2%={np.mean(rows[0.002]):.4f}",
          flush=True)
    return m


def main():
    X, y, g, names, *_ = load_trainval()
    hmm = compute_hmm_oofs(4)

    print("\n==== 1. post-processing of HMM log-odds (4 reps) ====")
    posts = {
        "raw": None,
        "smooth2": lambda o: smooth_doc(o, g, 2),
        "smooth4": lambda o: smooth_doc(o, g, 4),
        "median9": lambda o: median_doc(o, g, 9),
        "median17": lambda o: median_doc(o, g, 17),
    }
    best_post, best_m = "raw", -1
    for tag, p in posts.items():
        m = summ_line(tag, hmm, y, p)
        if m > best_m:
            best_m, best_post = m, tag
    print(f"  best post: {best_post} ({best_m:.4f}; exp22 3-rep ref {HMM_REF})")

    print("\n==== 2. paired rank-blends (1-w)*HMM + w*other ====")
    arms = {}
    z20 = np.load("exp20_oofs.npz")
    arms["lgbmE(sm4)"] = [smooth_doc(o, g, 4) for o in z20["lgbm"]]
    if os.path.exists("exp21_oofs.npz"):
        z21 = np.load("exp21_oofs.npz")
        for v in ("B4", "AB8"):
            if v in z21.files:
                arms[f"TCN {v}(sm4)"] = [smooth_doc(o, g, 4) for o in z21[v]]
    else:
        arms["TCN exp20(sm4)"] = [smooth_doc(o, g, 4) for o in z20["tcn"]]

    bases = {"HMMraw": hmm, "HMMsm2": [smooth_doc(o, g, 2) for o in hmm]}
    for bname, boofs in bases.items():
        bref = np.mean([tpr_at_fpr(o, y) for o in boofs])
        for aname, aoofs in arms.items():
            for w in (0.05, 0.1, 0.2):
                vals = {fp: [] for fp in FPRS}
                for oH, oA in zip(boofs, aoofs):
                    bl = (1 - w) * _rankpct(oH) + w * _rankpct(oA)
                    for fp in FPRS:
                        vals[fp].append(tpr_at_fpr(bl, y, fp))
                m = float(np.mean(vals[0.001])); s = float(np.std(vals[0.001]))
                print(f"  {bname} + {w:.2f}*{aname:14s} @0.1%={m:.4f} ± {s:.4f} "
                      f"(paired Δ vs base {m-bref:+.4f})  "
                      f"@0.05%={np.mean(vals[0.0005]):.4f}  "
                      f"@0.2%={np.mean(vals[0.002]):.4f}", flush=True)


if __name__ == "__main__":
    main()
