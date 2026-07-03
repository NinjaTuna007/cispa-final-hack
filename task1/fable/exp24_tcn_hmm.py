"""Experiment 24: can a TCN refine the HMM decode?

Per fold (same partitions as exp20/21/22/23): fit emp/argmax tables + HMM
transitions on train-fold docs; input channels to the TCN =
  [129 E-arm feats] + [HMM log-odds lo] + [4 per-state LLRs (doc_state_llrs)]
= 134 channels. TCN arch A (d16, ch56), 2 seeds, internal-val early stop.

Reports: TCN(+HMM ch) alone vs HMM-alone (paired, same folds), and rank-blend
HMM + w*TCN for w in {0.1, 0.2, 0.3, 0.5}. Saves exp24_oofs.npz.
"""
import os, time
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from lab import load_trainval, tpr_at_fpr, smooth_doc, doc_slices
import emp_llr, argmax_llr, kgw_llr
from exp22_hmm2 import doc_state_llrs, fit_trans, logodds_doc
from exp3_cnn import _rankpct, DEVICE
from exp20_tcn import _setup, _train_tcn_fold

FPRS = (0.001, 0.0005, 0.002)


def run(n_repeats=4, k=6):
    X, y, g, names, DOCS, Xk, _ = _setup()
    slices = doc_slices(g)
    uniq = np.unique(g)
    print(f"X={X.shape} device={DEVICE} reps={n_repeats} "
          f"feats=129+1(lo)+4(stateLLR)", flush=True)

    tcn_oofs, hmm_oofs = [], []
    for rep in range(n_repeats):
        t0 = time.time()
        rng = np.random.default_rng(rep)
        perm = rng.permutation(uniq)
        fold_of = {gg: i % k for i, gg in enumerate(perm)}
        fid = np.array([fold_of[gg] for gg in g])
        docfold = np.array([fold_of[uniq[i]] for i in range(len(DOCS))])
        oofT = np.zeros(len(y)); oofLO = np.zeros(len(y))
        for f in range(k):
            trn = np.where(fid != f)[0]; te = np.where(fid == f)[0]
            fit_docs = [DOCS[i] for i in range(len(DOCS)) if docfold[i] != f]
            Tg, Tt, kgw = emp_llr.fit_tables(fit_docs)
            Xe, _ = emp_llr.build_matrix(DOCS, Tg, Tt, kgw=kgw)
            tabs = argmax_llr.fit_match_tables(fit_docs)
            Xm, _ = argmax_llr.build_matrix(DOCS, tabs)
            trans = fit_trans(fit_docs)
            lo = np.concatenate([logodds_doc(d, Tg, Tt, tabs, trans)
                                 for d in DOCS])
            L = np.concatenate([doc_state_llrs(d, Tg, Tt, tabs) for d in DOCS])
            XF = np.concatenate([X, Xe, Xm, Xk, lo[:, None], L], 1)
            oofT[te] = _train_tcn_fold(XF, y, slices, trn, te)
            oofLO[te] = lo[te]
        tcn_oofs.append(oofT); hmm_oofs.append(oofLO)
        print(f"rep{rep} [{time.time()-t0:.0f}s] "
              f"TCN+hmm raw={tpr_at_fpr(oofT, y):.4f} "
              f"sm4={tpr_at_fpr(smooth_doc(oofT, g, 4), y):.4f} | "
              f"HMM={tpr_at_fpr(oofLO, y):.4f}", flush=True)

    np.savez_compressed("exp24_oofs.npz",
                        tcn=np.stack(tcn_oofs), hmm=np.stack(hmm_oofs))

    def summ(oo, post=None):
        rows = {fp: [] for fp in FPRS}
        for o in oo:
            s = post(o) if post else o
            for fp in FPRS:
                rows[fp].append(tpr_at_fpr(s, y, fp))
        return {fp: (float(np.mean(v)), float(np.std(v))) for fp, v in rows.items()}

    def line(tag, d):
        m, s = d[0.001]
        return (f"{tag:20s} @0.1%={m:.4f} ± {s:.4f}  "
                f"@0.05%={d[0.0005][0]:.4f}  @0.2%={d[0.002][0]:.4f}")

    print("\n==== TCN(+HMM channels) vs HMM alone (paired) ====")
    print(line("HMM raw", summ(hmm_oofs)))
    print(line("TCN+hmm raw", summ(tcn_oofs)))
    print(line("TCN+hmm sm4", summ(tcn_oofs, lambda o: smooth_doc(o, g, 4))))
    dT = [tpr_at_fpr(smooth_doc(oT, g, 4), y) - tpr_at_fpr(oH, y)
          for oT, oH in zip(tcn_oofs, hmm_oofs)]
    print(f"paired Δ (TCN sm4 - HMM) per rep: "
          + " ".join(f"{d:+.4f}" for d in dT))

    print("\n==== rank-blend (1-w)*HMM + w*TCN(+hmm) [TCN sm4] ====")
    for w in (0.1, 0.2, 0.3, 0.5):
        vals = {fp: [] for fp in FPRS}
        for oT, oH in zip(tcn_oofs, hmm_oofs):
            bl = (1 - w) * _rankpct(oH) + w * _rankpct(smooth_doc(oT, g, 4))
            for fp in FPRS:
                vals[fp].append(tpr_at_fpr(bl, y, fp))
        m = float(np.mean(vals[0.001])); s = float(np.std(vals[0.001]))
        print(f"  w={w:.1f}  @0.1%={m:.4f} ± {s:.4f}  "
              f"@0.05%={np.mean(vals[0.0005]):.4f}  "
              f"@0.2%={np.mean(vals[0.002]):.4f}", flush=True)


if __name__ == "__main__":
    reps = int(os.environ.get("EXP24_REPS", "4"))
    run(n_repeats=reps)
