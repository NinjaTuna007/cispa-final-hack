#!/usr/bin/env python3
"""v15b: JOINT (p x u x argmax-margin) emissions for gumbel/textseal.

v15a (additive margin channel) FAILED because margin and u are correlated —
adding their LLRs double-counts. Here the gumbel/textseal emissions become
one joint 3D histogram LLR over (p 3 bins x u 4 bins x margin 5 bins),
which models the correlation. Measured motivation: within the TOP p-bin the
margin still separates gumbel spans from clean at AUC 0.664 while u_g alone
is 0.556 — that is exactly the high-p pool (25% of wm mass) every previous
model missed.

Optional 6th 'mixed' state fit on unknown spans with the same joint
emissions (margins give it a voice; its earlier failure was silent
channels).

kgw/unigram/count etc. unchanged from v11. Leaderboard arbitrates.
"""
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOLUTION_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, SOLUTION_DIR)

spec = importlib.util.spec_from_file_location("rb", os.path.join(HERE, "run_best.py"))
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)
k2, hmm = rb.k2, rb.hmm

am_spec = importlib.util.spec_from_file_location(
    "am", os.path.join(SOLUTION_DIR, "strategies", "stacked_gbm",
                       "argmax_feats.py"))
am = importlib.util.module_from_spec(am_spec)
am_spec.loader.exec_module(am)

U_EDGES4 = np.array([0.0, 0.5, 0.87, 0.965, 1.0000001])
MG_EDGES5 = np.array([-np.inf, -3.0, 0.0, 2.0, 8.0, np.inf])
NB_P3, NB_U4, NB_M5 = 3, 4, 5
MIXED = os.environ.get("V15_MIXED", "1") == "1"

if MIXED and "mixed" not in hmm.STATES:
    hmm.STATES.append("mixed")
    hmm.NF = len(hmm.STATES)

_P3_EDGES = None


def p3_edges():
    global _P3_EDGES
    if _P3_EDGES is None:
        from common import data, pobs
        rows = data.load("train")
        pob = pobs.load_pobs("train", hmm.ENT_MODEL)
        allp = np.concatenate([pob[r["document_id"]] for r in rows])
        _P3_EDGES = np.quantile(allp, np.linspace(0, 1, NB_P3 + 1))
    return _P3_EDGES


def attach_joint(split, rows, obs_list):
    from common import pobs
    ids_map, p_map = am.load_topk(split)
    pob = pobs.load_pobs(split, hmm.ENT_MODEL)
    e3 = p3_edges()
    for r, o in zip(rows, obs_list):
        d = r["document_id"]
        f = am.doc_argmax_features(r["token_ids"], ids_map[d], p_map[d])
        p7 = pob[d]
        o["p3"] = np.clip(np.digitize(p7, e3) - 1, 0, NB_P3 - 1)
        o["u4g"] = np.clip(np.digitize(o["u_g"], U_EDGES4) - 1, 0, NB_U4 - 1)
        o["u4t"] = np.clip(np.digitize(o["u_t"], U_EDGES4) - 1, 0, NB_U4 - 1)
        o["m5g"] = np.clip(np.digitize(f["mg_g"], MG_EDGES5) - 1, 0, NB_M5 - 1)
        o["m5t"] = np.clip(np.digitize(f["mg_ts"], MG_EDGES5) - 1, 0, NB_M5 - 1)


_orig_fit = hmm.fit_params
_orig_em = hmm.emission_llr

SHAPE = (NB_P3, NB_U4, NB_M5)


def fit_params_joint(doc_list):
    P = _orig_fit(doc_list)
    h_cl_g = np.ones(SHAPE); h_cl_t = np.ones(SHAPE)
    h_gum = np.ones(SHAPE); h_ts = np.ones(SHAPE)
    h_mx_g = np.ones(SHAPE); h_mx_t = np.ones(SHAPE)
    mx_lens, n_mx, n_clean = [], 0, 0
    for obs, labels in doc_list:
        y = np.asarray(labels, int)
        n_clean += int((y == 0).sum())
        m = (y == 0) & obs["m_g"]
        np.add.at(h_cl_g, (obs["p3"][m], obs["u4g"][m], obs["m5g"][m]), 1.0)
        m = (y == 0) & obs["m_t"]
        np.add.at(h_cl_t, (obs["p3"][m], obs["u4t"][m], obs["m5t"][m]), 1.0)
        for (i, j) in hmm.spans_of(y):
            fam = hmm.assign_family(obs, i, j)
            sl = slice(i, j)
            if fam == "gumbel":
                m = obs["m_g"][sl]
                np.add.at(h_gum, (obs["p3"][sl][m], obs["u4g"][sl][m],
                                  obs["m5g"][sl][m]), 1.0)
            elif fam == "textseal":
                m = obs["m_t"][sl]
                np.add.at(h_ts, (obs["p3"][sl][m], obs["u4t"][sl][m],
                                 obs["m5t"][sl][m]), 1.0)
            elif fam in ("unknown", "mixed") and MIXED:
                m = obs["m_g"][sl]
                np.add.at(h_mx_g, (obs["p3"][sl][m], obs["u4g"][sl][m],
                                   obs["m5g"][sl][m]), 1.0)
                m = obs["m_t"][sl]
                np.add.at(h_mx_t, (obs["p3"][sl][m], obs["u4t"][sl][m],
                                   obs["m5t"][sl][m]), 1.0)
                n_mx += 1
                mx_lens.append(j - i)

    def _llr(h_wm, h_cl):
        # conditional on p3-bin: normalize over (u, mg) within each p slab
        pw = h_wm / h_wm.sum(axis=(1, 2), keepdims=True)
        pc = h_cl / h_cl.sum(axis=(1, 2), keepdims=True)
        return np.log(pw / pc)

    def _cond_llr(h_wm, h_cl):
        # margin info BEYOND (p,u): normalize over the margin axis only
        pw = h_wm / h_wm.sum(axis=2, keepdims=True)
        pc = h_cl / h_cl.sum(axis=2, keepdims=True)
        return np.log(pw / pc)

    P["j_gum"] = _llr(h_gum, h_cl_g)
    P["j_ts"] = _llr(h_ts, h_cl_t)
    P["c_gum"] = _cond_llr(h_gum, h_cl_g)
    P["c_ts"] = _cond_llr(h_ts, h_cl_t)
    if MIXED:
        P["j_mx_g"] = _llr(h_mx_g, h_cl_g)
        P["j_mx_t"] = _llr(h_mx_t, h_cl_t)
        P["c_mx_g"] = _cond_llr(h_mx_g, h_cl_g)
        P["c_mx_t"] = _cond_llr(h_mx_t, h_cl_t)
        P["a"]["mixed"] = max(n_mx, 0.5) / max(n_clean, 1)
        P["b"]["mixed"] = 1.0 / max(np.mean(mx_lens) if mx_lens else 80.0, 5.0)
        P["n_spans"]["mixed"] = n_mx
    return P


MODE = os.environ.get("V15_MODE", "joint")   # 'joint' or 'cond'


def emission_llr_joint(obs, P):
    L = _orig_em(obs, P)
    if "j_gum" not in P:
        return L
    idx_g = (obs["p3"], obs["u4g"], obs["m5g"])
    idx_t = (obs["p3"], obs["u4t"], obs["m5t"])
    if MODE == "joint":
        L[:, 1] = np.where(obs["m_g"], P["j_gum"][idx_g], 0.0)
        L[:, 2] = np.where(obs["m_t"], P["j_ts"][idx_t], 0.0)
    else:  # 'cond': v11 fine emissions + conditional margin extra
        L[:, 1] = L[:, 1] + np.where(obs["m_g"], P["c_gum"][idx_g], 0.0)
        L[:, 2] = L[:, 2] + np.where(obs["m_t"], P["c_ts"][idx_t], 0.0)
    if MIXED and "j_mx_g" in P and L.shape[1] > 5:
        if MODE == "joint":
            L[:, 5] = (np.where(obs["m_g"], P["j_mx_g"][idx_g], 0.0)
                       + np.where(obs["m_t"], P["j_mx_t"][idx_t], 0.0))
        else:
            L[:, 5] = (np.where(obs["m_g"], P["c_mx_g"][idx_g], 0.0)
                       + np.where(obs["m_t"], P["c_mx_t"][idx_t], 0.0))
    return L


hmm.fit_params = fit_params_joint
hmm.emission_llr = emission_llr_joint


def load_split_joint(split):
    rows, obs_list = k2.load_split2(split)
    attach_joint(split, rows, obs_list)
    return rows, obs_list


def main():
    print(f"=== v15b: joint (p x u x margin) emissions, mixed={MIXED} ===")
    tr_rows, tr_obs = load_split_joint("train")
    va_rows, va_obs = load_split_joint("validation")
    tr_docs = [(o, r["labels"]) for o, r in zip(tr_obs, tr_rows)]

    P = rb.em_fit(tr_docs)
    if MIXED:
        print("  spans:", P["n_spans"])
    t = hmm.pooled_tpr(rb.score(tr_obs, P), tr_rows)
    v = hmm.pooled_tpr(rb.score(va_obs, P), va_rows)
    print(f"  train {t:.4f} (v11 0.3926)   val {v:.4f} (v11 0.4426, v13 0.4447)")

    if os.environ.get("V15_TEST", "0") == "1":
        print("refit train+val -> test scores")
        all_docs = tr_docs + [(o, r["labels"]) for o, r in zip(va_obs, va_rows)]
        P_all = rb.em_fit(all_docs)
        te_rows, te_obs = load_split_joint("test")
        s_te = rb.score(te_obs, P_all)
        hmm.write_scores(te_rows, s_te,
                         os.path.join(HERE, "scores_test_joint.jsonl"))


if __name__ == "__main__":
    main()
