"""Experiment 20: dilated 1D residual TCN on the E-arm feature set.

Same features as exp15's E arm  =  [X67 base + emp_llr + argmax_llr + kgw_llr],
under the SAME repeated grouped-document OOF protocol (n_repeats x k=6,
rng = np.random.default_rng(rep), perm over unique groups, fold i%k).

Per fold (honest):
  * emp_llr.fit_tables / argmax_llr.fit_match_tables on TRAIN-FOLD docs only,
    kgw_llr.build_matrix fit-free (computed once);
  * standardize on train-fold tokens;
  * train a residual dilated TCN (2 seeds, internal val docs for early stopping
    on val pooled TPR@0.1%), predict the held-out fold;
  * also fit the lgbm bag3 E-arm in the SAME folds (paired) for the rank-blend.

Reports TCN-alone OOF (with/without smooth_doc(.,4)) and rank-blend with the
lgbm E-arm at w={0.1,0.2,0.3} on TCN. Model code adapted from exp3_cnn.py.

Re-runnable full-fit: fit_full_tcn() (tables on all 180) + predict_test_tcn()
(test feature build mirrors build_v4.py). Test inference is NOT run here.
"""
from __future__ import annotations
import os, time
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from lab import load_trainval, load, tpr_at_fpr, smooth_doc, doc_slices
import lightgbm as lgb
import emp_llr, argmax_llr, kgw_llr
from exp3_cnn import (train_model, predict_docs, docs_in, _rankpct, DEVICE)

FPRS = (0.001, 0.0005, 0.002)

# lgbm E-arm config — identical to exp15_kgw.py
LGB = dict(objective="binary", learning_rate=0.05, num_leaves=31,
           min_child_samples=200, reg_lambda=5.0, feature_fraction=0.7,
           bagging_fraction=0.7, bagging_freq=1, n_estimators=300,
           verbosity=-1, n_jobs=-1)

# TCN config (dil 1..16 was the best CNN variant in exp3; richer input here)
TCN_CFG = dict(ch=56, dropout=0.15, lr=2e-3, wd=1e-4, bs=32,
               max_ep=50, patience=8, seed0=0, dil=(1, 2, 4, 8, 16))
N_SEEDS = 2
VAL_FRAC = 0.18


def bag_predict(Xtr, ytr, Xte, bags=3):
    ps = []
    for s in range(bags):
        p = dict(LGB); p["random_state"] = s
        clf = lgb.LGBMClassifier(**p)
        clf.fit(Xtr, ytr)
        ps.append(clf.predict_proba(Xte)[:, 1])
    return np.mean(ps, 0)


# --------------------------------------------------------------------------- #
#  Shared setup
# --------------------------------------------------------------------------- #
def _setup():
    X, y, g, names, doc_ids, doc_lens = load_trainval()
    DOCS = emp_llr.load_docs("train") + emp_llr.load_docs("validation")
    split_of = {d["id"]: ("train" if d["id"].startswith("train") else "validation")
                for d in DOCS}
    argmax_llr.attach_argmax(DOCS, split_of)
    kgw_llr.attach_kgw_mass(DOCS, split_of)
    assert (np.concatenate([d["y"] for d in DOCS]) == y).all(), "doc/token order mismatch"
    Xk, kcols = kgw_llr.build_matrix(DOCS)          # fit-free -> compute once
    return X, y, g, names, DOCS, Xk, kcols


def _sanitize(XE):
    # argmax-cache float16 overflow leaves +inf in a couple of columns; lgbm
    # tolerates it but it turns TCN standardization into NaN. Zero non-finite.
    return np.nan_to_num(XE, nan=0.0, posinf=0.0, neginf=0.0)


def _train_tcn_fold(XE, y, slices, trn, te):
    """Standardize on trn, train N_SEEDS TCNs w/ internal val, predict te.
    Returns rank-averaged prediction over te (len(te))."""
    XE = _sanitize(XE)
    mu = XE[trn].mean(0); sd = XE[trn].std(0) + 1e-6
    Xs = np.clip((XE - mu) / sd, -8.0, 8.0).astype(np.float32)
    tr_docs = docs_in(trn, slices)
    te_docs = docs_in(te, slices)
    rng = np.random.default_rng(TCN_CFG["seed0"] + len(trn))
    perm = rng.permutation(len(tr_docs))
    nval = max(4, int(round(VAL_FRAC * len(tr_docs))))
    val_docs = [tr_docs[i] for i in perm[:nval]]
    fit_docs = [tr_docs[i] for i in perm[nval:]]
    preds = np.zeros(len(te), np.float64)
    for s in range(N_SEEDS):
        model = train_model(fit_docs, val_docs, Xs, y, XE.shape[1], TCN_CFG,
                            seed=1000 * s + TCN_CFG["seed0"])
        p = predict_docs(model, te_docs, Xs)   # concat in te doc order == te
        preds += _rankpct(p)
    return preds / N_SEEDS


# --------------------------------------------------------------------------- #
#  Main experiment driver
# --------------------------------------------------------------------------- #
def run(n_repeats=4, k=6):
    X, y, g, names, DOCS, Xk, _ = _setup()
    slices = doc_slices(g)
    uniq = np.unique(g)
    base = tpr_at_fpr(X[:, names.index("zmax_w22")], y)
    print(f"X={X.shape} docs={len(DOCS)} device={DEVICE} reps={n_repeats} "
          f"baseline={base:.4f}", flush=True)

    tcn_oofs = []       # per-repeat raw TCN oof
    lgbm_oofs = []      # per-repeat lgbm E oof (probs)
    for rep in range(n_repeats):
        t0 = time.time()
        rng = np.random.default_rng(rep)
        perm = rng.permutation(uniq)
        fold_of = {gg: i % k for i, gg in enumerate(perm)}
        fid = np.array([fold_of[gg] for gg in g])
        docfold = np.array([fold_of[uniq[i]] for i in range(len(DOCS))])
        oofT = np.zeros(len(y)); oofE = np.zeros(len(y))
        for f in range(k):
            trn = np.where(fid != f)[0]; te = np.where(fid == f)[0]
            fit_docs = [DOCS[i] for i in range(len(DOCS)) if docfold[i] != f]
            Tg, Tt, kgw = emp_llr.fit_tables(fit_docs)
            Xe, _ = emp_llr.build_matrix(DOCS, Tg, Tt, kgw=kgw)
            tabs = argmax_llr.fit_match_tables(fit_docs)
            Xm, _ = argmax_llr.build_matrix(DOCS, tabs)
            XE = np.concatenate([X, Xe, Xm, Xk], 1)
            oofT[te] = _train_tcn_fold(XE, y, slices, trn, te)
            oofE[te] = bag_predict(XE[trn], y[trn], XE[te], bags=3)
        tcn_oofs.append(oofT); lgbm_oofs.append(oofE)
        traw = tpr_at_fpr(oofT, y); tsm = tpr_at_fpr(smooth_doc(oofT, g, 4), y)
        eraw = tpr_at_fpr(smooth_doc(oofE, g, 4), y)
        print(f"rep{rep} [{time.time()-t0:.0f}s] TCN raw={traw:.4f} "
              f"sm4={tsm:.4f} | lgbmE sm4={eraw:.4f}", flush=True)

    # ---- TCN-alone summary (with / without smooth) ----
    def summ(oofs, post):
        rows = {fp: [] for fp in FPRS}
        for oof in oofs:
            s = post(oof) if post else oof
            for fp in FPRS:
                rows[fp].append(tpr_at_fpr(s, y, fp))
        return {fp: (float(np.mean(v)), float(np.std(v))) for fp, v in rows.items()}

    raw = summ(tcn_oofs, None)
    sm = summ(tcn_oofs, lambda o: smooth_doc(o, g, 4))
    lE = summ(lgbm_oofs, lambda o: smooth_doc(o, g, 4))

    def line(tag, d):
        m, s = d[0.001]
        return (f"{tag:22s} @0.1%={m:.4f} ± {s:.4f}  "
                f"@0.05%={d[0.0005][0]:.4f}  @0.2%={d[0.002][0]:.4f}")

    print("\n==== TCN alone ====")
    print(line("TCN raw", raw))
    print(line("TCN smooth_doc(.,4)", sm))
    print("\n==== lgbm E-arm (same folds, sanity vs exp15 0.3242) ====")
    print(line("lgbm E sm4", lE))

    # save best TCN variant (last repeat's oof of the better-scoring variant)
    best_raw = raw[0.001][0] >= sm[0.001][0]
    best_oof = tcn_oofs[-1] if best_raw else smooth_doc(tcn_oofs[-1], g, 4)
    np.save("exp20_tcn_oof.npy", best_oof)
    # keep ALL per-repeat OOFs so blend sweeps can rerun without recompute
    np.savez_compressed("exp20_oofs.npz",
                        tcn=np.stack(tcn_oofs), lgbm=np.stack(lgbm_oofs))
    print(f"\nsaved exp20_tcn_oof.npy  (variant="
          f"{'raw' if best_raw else 'sm4'}, last repeat) + exp20_oofs.npz",
          flush=True)

    blend_sweep(tcn_oofs, lgbm_oofs, y, g)


def blend_sweep(tcn_oofs, lgbm_oofs, y, g,
                ws=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0)):
    """Paired per-repeat rank-blend  (1-w)*lgbmE + w*TCN, both smooth_doc(.,4).
    w=1.0 is TCN-only (rank of smoothed TCN) for reference."""
    print("\n==== rank-blend  (1-w)*lgbmE + w*TCN   (both smooth_doc,4) ====")
    best = (-1.0, 0.0, None)
    for w in ws:
        vals = {fp: [] for fp in FPRS}
        for oT, oE in zip(tcn_oofs, lgbm_oofs):
            rT = _rankpct(smooth_doc(oT, g, 4))
            rE = _rankpct(smooth_doc(oE, g, 4))
            bl = (1 - w) * rE + w * rT
            for fp in FPRS:
                vals[fp].append(tpr_at_fpr(bl, y, fp))
        m = float(np.mean(vals[0.001])); s = float(np.std(vals[0.001]))
        if m > best[0]:
            best = (m, s, w)
        print(f"  w(TCN)={w:.1f}  @0.1%={m:.4f} ± {s:.4f}  "
              f"@0.05%={np.mean(vals[0.0005]):.4f}  "
              f"@0.2%={np.mean(vals[0.002]):.4f}", flush=True)
    print(f"  ARGMAX: w(TCN)={best[2]:.1f}  @0.1%={best[0]:.4f} ± {best[1]:.4f}",
          flush=True)


# --------------------------------------------------------------------------- #
#  Re-runnable full-fit + test prediction (NOT executed here)
# --------------------------------------------------------------------------- #
def fit_full_tcn(n_seeds=4, val_frac=0.15):
    """Fit emp/argmax tables on ALL 180 labeled docs, build the full E-arm
    matrix, standardize globally, and train an ensemble of TCNs on all docs.
    Returns a bundle usable by predict_test_tcn()."""
    X, y, g, names, DOCS, Xk, kcols = _setup()
    Tg, Tt, kgw = emp_llr.fit_tables(DOCS)
    tabs = argmax_llr.fit_match_tables(DOCS)
    Xe, ecols = emp_llr.build_matrix(DOCS, Tg, Tt, kgw=kgw)
    Xm, mcols = argmax_llr.build_matrix(DOCS, tabs)
    XE = _sanitize(np.concatenate([X, Xe, Xm, Xk], 1))
    mu = XE.mean(0); sd = XE.std(0) + 1e-6
    Xs = np.clip((XE - mu) / sd, -8.0, 8.0).astype(np.float32)
    slices = doc_slices(g)
    rng = np.random.default_rng(TCN_CFG["seed0"])
    models = []
    for s in range(n_seeds):
        perm = rng.permutation(len(slices))
        nval = max(6, int(round(val_frac * len(slices))))
        val_docs = [slices[i] for i in perm[:nval]]
        fit_docs = [slices[i] for i in perm[nval:]]
        m = train_model(fit_docs, val_docs, Xs, y, XE.shape[1], TCN_CFG,
                        seed=1000 * s)
        models.append(m)
    return {"models": models, "mu": mu, "sd": sd,
            "Tg": Tg, "Tt": Tt, "kgw": kgw, "tabs": tabs,
            "ecols": ecols, "mcols": mcols, "kcols": kcols}


def predict_test_tcn(bundle, split="test"):
    """Score a split with a fit_full_tcn bundle (feature build mirrors build_v4).
    Returns (scores, y, groups). Test inference is NOT run in this module."""
    Xte, yte, gte, _, te_ids, te_lens = load(split)
    TDOCS = emp_llr.load_docs(split)
    argmax_llr.attach_argmax(TDOCS, {d["id"]: split for d in TDOCS})
    kgw_llr.attach_kgw_mass(TDOCS, {d["id"]: split for d in TDOCS})
    Xe_t, _ = emp_llr.build_matrix(TDOCS, bundle["Tg"], bundle["Tt"],
                                   kgw=bundle["kgw"], cols=bundle["ecols"])
    Xm_t, _ = argmax_llr.build_matrix(TDOCS, bundle["tabs"], cols=bundle["mcols"])
    Xk_t, _ = kgw_llr.build_matrix(TDOCS, cols=bundle["kcols"])
    XE_t = _sanitize(np.concatenate([Xte, Xe_t, Xm_t, Xk_t], 1))
    assert [d["id"] for d in TDOCS] == list(te_ids)
    Xs = np.clip((XE_t - bundle["mu"]) / bundle["sd"], -8.0, 8.0).astype(np.float32)
    slices = doc_slices(gte)
    acc = np.zeros(len(XE_t), np.float64)
    for m in bundle["models"]:
        acc += _rankpct(predict_docs(m, slices, Xs))
    return acc / len(bundle["models"]), yte, gte


if __name__ == "__main__":
    reps = int(os.environ.get("EXP20_REPS", "4"))
    run(n_repeats=reps)
