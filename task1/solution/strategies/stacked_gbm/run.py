#!/usr/bin/env python3
"""Stacked GBM: supervised per-token watermark scorer over ALL signals.

WHY: the HMM family (v4-v14) peaked at public 0.3914. Its emissions are
hand-binned 1-2D tables and its structure is linear-chain — it cannot learn
interactions like "green bit matters only when g0 is low AND p is mid AND
the 32-token neighborhood is already suspicious". A gradient-boosted tree
model trained on the 180 labeled docs (~280k tokens) learns exactly those.

Features per token (~50):
  raw channels: u_g, u_t (exact null CDFs), kgw green bit + keep mask,
    unigram bit + keep mask, 7B g0/u0 green masses, 7B p_obs (log),
    novelty masks;
  model-based: the 4 per-channel LLRs from the v11 emission fit AND the
    flat + count-augmented HMM posterior log-odds (stacking on v11/v13);
  context: rolling means of channel evidence over windows {8,16,32,64,128}
    (centered, cumsum-based), rolling green-rate excess, doc-relative
    position, log doc length.

Protocol: fit on train -> report val TPR (honest); refit on train+val ->
scores_test_gbm.jsonl. Per the 2026-07-02 evening decision: the 90-doc val
is small — the LEADERBOARD is the arbiter, val is a sanity check only.
"""
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOLUTION_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, SOLUTION_DIR)

HMM_DIR = os.path.join(SOLUTION_DIR, "strategies", "hmm_posterior")

spec = importlib.util.spec_from_file_location("rb", os.path.join(HMM_DIR, "run_best.py"))
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)
spec2 = importlib.util.spec_from_file_location("cp", os.path.join(HMM_DIR, "ablate_countprior.py"))
cp = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(cp)
# both modules must share ONE hmm instance (cp loads its own rb) — use cp's
rb = cp.rb
k2, hmm = cp.k2, cp.hmm

WINDOWS = (8, 16, 32, 64, 128)


def rolling_mean(x, w):
    """Centered rolling mean, edge-truncated."""
    n = len(x)
    cs = np.concatenate([[0.0], np.cumsum(x)])
    half = w // 2
    lo = np.maximum(0, np.arange(n) - half)
    hi = np.minimum(n, np.arange(n) + half + 1)
    return (cs[hi] - cs[lo]) / (hi - lo)


def doc_features(obs, P, lo_flat, lo_count):
    n = obs["n"]
    L = hmm.emission_llr(obs, P)                     # (n,5) masked LLRs
    Lb = rb.bonus_llr_all(obs, P)                    # unmasked LLRs
    q0 = P["q0_kgw2d"][obs["hbin"], obs["gbin"]]
    g_exc = np.where(obs["keep_k"], obs["g"] - q0, 0.0)
    pos = np.arange(n) / max(n - 1, 1)

    cols = [
        obs["u_g"], obs["u_t"],
        obs["g"].astype(float), obs["keep_k"].astype(float),
        obs["uni"].astype(float), obs["keep_u"].astype(float),
        obs["g0c"], np.log(np.clip(obs["p7"], 1e-8, 1.0)),
        obs["m_g"].astype(float), obs["m_t"].astype(float),
        obs["hbin"].astype(float), obs["gbin"].astype(float),
        L[:, 1], L[:, 2], L[:, 3], L[:, 4],
        Lb[:, 1], Lb[:, 2], Lb[:, 3], Lb[:, 4],
        Lb[:, 1:].max(axis=1),
        lo_flat, lo_count,
        pos, np.full(n, np.log(n)),
        g_exc,
    ]
    ch_max = Lb[:, 1:].max(axis=1)
    for w in WINDOWS:
        cols.append(rolling_mean(L[:, 1], w))
        cols.append(rolling_mean(L[:, 2], w))
        cols.append(rolling_mean(L[:, 3], w))
        cols.append(rolling_mean(ch_max, w))
        cols.append(rolling_mean(g_exc, w))
        cols.append(rolling_mean(lo_flat, w))
    return np.stack(cols, axis=1).astype(np.float32)


def attach_extras(split, rows, obs_list):
    from common import pobs, greenmass
    pmap = pobs.load_pobs(split, "Qwen/Qwen2.5-7B-Instruct")
    g0map, _ = greenmass.load_greenmass(split, "Qwen/Qwen2.5-7B-Instruct")
    for r, o in zip(rows, obs_list):
        o["p7"] = pmap[r["document_id"]].astype(float)
        o["g0c"] = g0map[r["document_id"]].astype(float)


def build_matrix(split, rows, obs_list, P, lcp):
    lo_flat = rb.score(obs_list, P)
    lo_count = cp.score_count(obs_list, P, lcp)
    X = [doc_features(o, P, lf, lc)
         for o, lf, lc in zip(obs_list, lo_flat, lo_count)]
    return X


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
        max_iter=400, learning_rate=0.08, max_depth=None, max_leaf_nodes=63,
        min_samples_leaf=200, l2_regularization=1.0,
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=25,
        random_state=seed)
    clf.fit(X, y)
    return clf


def predict(clf, X_list):
    return [clf.predict_proba(X)[:, 1] for X in X_list]


def write_scores(rows, scores_list, out_path):
    import json
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for r, sc in zip(rows, scores_list):
            assert len(sc) == len(r["token_ids"])
            v = np.clip(np.round(sc, 6), 0.0, 1.0)
            fh.write(json.dumps({"document_id": r["document_id"],
                                 "scores": [float(x) for x in v]},
                                separators=(",", ":")) + "\n")
    os.replace(tmp, out_path)
    print(f"  wrote {out_path} ({len(rows)} docs)")


def main():
    print("=== stacked GBM over channel/HMM/context features ===")
    tr_rows, tr_obs = k2.load_split2("train")
    va_rows, va_obs = k2.load_split2("validation")
    attach_extras("train", tr_rows, tr_obs)
    attach_extras("validation", va_rows, va_obs)
    tr_docs = [(o, r["labels"]) for o, r in zip(tr_obs, tr_rows)]

    print("fit HMM stack on TRAIN, build features")
    P_tr = rb.em_fit(tr_docs)
    lcp_tr = np.log(cp.count_prior(tr_docs))
    X_tr = build_matrix("train", tr_rows, tr_obs, P_tr, lcp_tr)
    X_va = build_matrix("validation", va_rows, va_obs, P_tr, lcp_tr)
    y_tr = [np.asarray(r["labels"], int) for r in tr_rows]

    print("train GBM on train only -> honest val")
    clf = fit_gbm(X_tr, y_tr)
    print(f"  GBM iters used: {clf.n_iter_}")
    s_tr = predict(clf, X_tr)
    s_va = predict(clf, X_va)
    print(f"  train TPR (in-sample!) = {tpr_at(s_tr, tr_rows):.4f}")
    print(f"  val   TPR              = {tpr_at(s_va, va_rows):.4f}"
          f"   (v13 single 0.4447, v14 ens 0.4463)")

    print("refit HMM + GBM on train+val -> test")
    all_docs = tr_docs + [(o, r["labels"]) for o, r in zip(va_obs, va_rows)]
    P_all = rb.em_fit(all_docs)
    lcp_all = np.log(cp.count_prior(all_docs))
    X_tr2 = build_matrix("train", tr_rows, tr_obs, P_all, lcp_all)
    X_va2 = build_matrix("validation", va_rows, va_obs, P_all, lcp_all)
    y_va = [np.asarray(r["labels"], int) for r in va_rows]
    clf_all = fit_gbm(X_tr2 + X_va2, y_tr + y_va)

    te_rows, te_obs = k2.load_split2("test")
    attach_extras("test", te_rows, te_obs)
    X_te = build_matrix("test", te_rows, te_obs, P_all, lcp_all)
    s_te = predict(clf_all, X_te)
    write_scores(te_rows, s_te, os.path.join(HERE, "scores_test_gbm.jsonl"))


if __name__ == "__main__":
    main()
