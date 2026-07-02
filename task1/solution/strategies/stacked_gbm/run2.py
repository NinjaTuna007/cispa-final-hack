#!/usr/bin/env python3
"""Stacked GBM v2: cross-fitted HMM features + argmax-margin features.

Fixes vs run.py v1 (val 0.3821, below the HMM):
  1. CROSS-FITTING: v1 computed HMM-posterior/LLR features on the same docs
     the HMM was fit on -> optimistic features at train time, pessimistic at
     inference -> the GBM learned to over-trust them. Now train docs are
     split into 2 folds; each fold's features come from an HMM fit on the
     OTHER fold (val/test features from the full-train HMM as before).
  2. ARGMAX-MARGIN features (strategies/stacked_gbm/argmax_feats.py):
     am/margin per key + rolling means — the only signal that reaches the
     high-p 'unknown' pool (AUC 0.66 in the top p-bin where u_g is 0.56).

Leaderboard arbitrates; val is a sanity check.
"""
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOLUTION_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, SOLUTION_DIR)

HMM_DIR = os.path.join(SOLUTION_DIR, "strategies", "hmm_posterior")

spec2 = importlib.util.spec_from_file_location("cp", os.path.join(HMM_DIR, "ablate_countprior.py"))
cp = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(cp)
rb, k2, hmm = cp.rb, cp.k2, cp.hmm

am_spec = importlib.util.spec_from_file_location("am", os.path.join(HERE, "argmax_feats.py"))
am = importlib.util.module_from_spec(am_spec)
am_spec.loader.exec_module(am)

WINDOWS = (8, 16, 32, 64, 128)


def rolling_mean(x, w):
    n = len(x)
    cs = np.concatenate([[0.0], np.cumsum(x)])
    half = w // 2
    lo = np.maximum(0, np.arange(n) - half)
    hi = np.minimum(n, np.arange(n) + half + 1)
    return (cs[hi] - cs[lo]) / (hi - lo)


def doc_features(obs, P, lo_flat, lo_count, amf):
    n = obs["n"]
    L = hmm.emission_llr(obs, P)
    Lb = rb.bonus_llr_all(obs, P)
    q0 = P["q0_kgw2d"][obs["hbin"], obs["gbin"]]
    g_exc = np.where(obs["keep_k"], obs["g"] - q0, 0.0)
    pos = np.arange(n) / max(n - 1, 1)
    ch_max = Lb[:, 1:].max(axis=1)

    cols = [
        obs["u_g"], obs["u_t"],
        obs["g"].astype(float), obs["keep_k"].astype(float),
        obs["uni"].astype(float), obs["keep_u"].astype(float),
        obs["g0c"], np.log(np.clip(obs["p7"], 1e-8, 1.0)),
        obs["m_g"].astype(float), obs["m_t"].astype(float),
        obs["hbin"].astype(float), obs["gbin"].astype(float),
        L[:, 1], L[:, 2], L[:, 3], L[:, 4],
        Lb[:, 1], Lb[:, 2], Lb[:, 3], Lb[:, 4],
        ch_max, lo_flat, lo_count,
        pos, np.full(n, np.log(n)), g_exc,
        amf["am_g"], amf["mg_g"], amf["am_ts"], amf["mg_ts"],
        amf["am_a"], amf["am_b"],
    ]
    for w in WINDOWS:
        cols.append(rolling_mean(L[:, 1], w))
        cols.append(rolling_mean(L[:, 2], w))
        cols.append(rolling_mean(L[:, 3], w))
        cols.append(rolling_mean(ch_max, w))
        cols.append(rolling_mean(g_exc, w))
        cols.append(rolling_mean(lo_flat, w))
        cols.append(rolling_mean(amf["am_g"], w))
        cols.append(rolling_mean(amf["mg_g"], w))
        cols.append(rolling_mean(amf["am_ts"], w))
    return np.stack(cols, axis=1).astype(np.float32)


def attach_extras(split, rows, obs_list):
    from common import pobs, greenmass
    pmap = pobs.load_pobs(split, "Qwen/Qwen2.5-7B-Instruct")
    g0map, _ = greenmass.load_greenmass(split, "Qwen/Qwen2.5-7B-Instruct")
    ids_map, p_map = am.load_topk(split)
    for r, o in zip(rows, obs_list):
        d = r["document_id"]
        o["p7"] = pmap[d].astype(float)
        o["g0c"] = g0map[d].astype(float)
        o["amf"] = am.doc_argmax_features(r["token_ids"], ids_map[d], p_map[d])


def features_for(rows, obs_list, P, lcp):
    lo_flat = rb.score(obs_list, P)
    lo_count = cp.score_count(obs_list, P, lcp)
    return [doc_features(o, P, lf, lc, o["amf"])
            for o, lf, lc in zip(obs_list, lo_flat, lo_count)]


def tpr_at(scores_list, rows):
    from common import metric
    s = np.concatenate(scores_list)
    y = np.concatenate([np.asarray(r["labels"], int) for r in rows])
    return metric.tpr_at_fpr(s, y, 0.001)


def fit_gbm(X_list, y_list, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    X = np.concatenate(X_list)
    y = np.concatenate(y_list)
    clf = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
        min_samples_leaf=400, l2_regularization=3.0,
        early_stopping=True, validation_fraction=0.15, n_iter_no_change=20,
        random_state=seed)
    clf.fit(X, y)
    return clf


def main():
    print("=== stacked GBM v2: cross-fitted + argmax margins ===")
    tr_rows, tr_obs = k2.load_split2("train")
    va_rows, va_obs = k2.load_split2("validation")
    attach_extras("train", tr_rows, tr_obs)
    attach_extras("validation", va_rows, va_obs)
    y_tr = [np.asarray(r["labels"], int) for r in tr_rows]
    y_va = [np.asarray(r["labels"], int) for r in va_rows]

    # ---- cross-fitted train features (2 folds) ----
    rng = np.random.RandomState(0)
    perm = rng.permutation(len(tr_rows))
    folds = [perm[: len(perm) // 2], perm[len(perm) // 2:]]
    X_tr = [None] * len(tr_rows)
    for f in range(2):
        fit_idx, feat_idx = folds[1 - f], folds[f]
        docs = [(tr_obs[i], tr_rows[i]["labels"]) for i in fit_idx]
        P_f = rb.em_fit(docs)
        lcp_f = np.log(cp.count_prior(docs))
        rows_f = [tr_rows[i] for i in feat_idx]
        obs_f = [tr_obs[i] for i in feat_idx]
        Xf = features_for(rows_f, obs_f, P_f, lcp_f)
        for i, x in zip(feat_idx, Xf):
            X_tr[i] = x
        print(f"  fold {f} features done")

    # ---- val features from full-train HMM (honest) ----
    tr_docs = [(o, r["labels"]) for o, r in zip(tr_obs, tr_rows)]
    P_tr = rb.em_fit(tr_docs)
    lcp_tr = np.log(cp.count_prior(tr_docs))
    X_va = features_for(va_rows, va_obs, P_tr, lcp_tr)

    clf = fit_gbm(X_tr, y_tr)
    print(f"  GBM iters: {clf.n_iter_}")
    s_va = [clf.predict_proba(X)[:, 1] for X in X_va]
    print(f"  val TPR = {tpr_at(s_va, va_rows):.4f}   (HMM v13 0.4447)")

    print("refit on train+val (cross-fitted across the 180 docs) -> test")
    all_rows = list(tr_rows) + list(va_rows)
    all_obs = tr_obs + va_obs
    y_all = y_tr + y_va
    perm = rng.permutation(len(all_rows))
    folds = [perm[: len(perm) // 2], perm[len(perm) // 2:]]
    X_all = [None] * len(all_rows)
    for f in range(2):
        fit_idx, feat_idx = folds[1 - f], folds[f]
        docs = [(all_obs[i], all_rows[i]["labels"]) for i in fit_idx]
        P_f = rb.em_fit(docs)
        lcp_f = np.log(cp.count_prior(docs))
        Xf = features_for([all_rows[i] for i in feat_idx],
                          [all_obs[i] for i in feat_idx], P_f, lcp_f)
        for i, x in zip(feat_idx, Xf):
            X_all[i] = x
    clf_all = fit_gbm(X_all, y_all)

    all_docs = [(o, r["labels"]) for o, r in zip(all_obs, all_rows)]
    P_all = rb.em_fit(all_docs)
    lcp_all = np.log(cp.count_prior(all_docs))
    te_rows, te_obs = k2.load_split2("test")
    attach_extras("test", te_rows, te_obs)
    X_te = features_for(te_rows, te_obs, P_all, lcp_all)
    s_te = [clf_all.predict_proba(X)[:, 1] for X in X_te]

    import json
    out = os.path.join(HERE, "scores_test_gbm2.jsonl")
    tmp = out + ".tmp"
    with open(tmp, "w") as fh:
        for r, sc in zip(te_rows, s_te):
            assert len(sc) == len(r["token_ids"])
            v = np.clip(np.round(sc, 6), 0.0, 1.0)
            fh.write(json.dumps({"document_id": r["document_id"],
                                 "scores": [float(x) for x in v]},
                                separators=(",", ":")) + "\n")
    os.replace(tmp, out)
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
