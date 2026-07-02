#!/usr/bin/env python3
"""Ablation: 2D kgw emission — q1 AND clean q0 fit per (p-bin x g0-bin) cell.

The pure exact-g0 emission failed (train 0.2955/val 0.3659 < v4): conditioning
on g0 alone explains away the variance carrying the signal. This is the hybrid
from the handoff list: keep the p-binned marginal structure, ADD g0 binning,
and fit the null rate q0 empirically per cell from clean tokens (not the
analytic q0=g0, which trusts the proxy too much).

Gate: BOTH train > 0.3015 and val > 0.3718 (v4) before test scores are written.
"""
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOLUTION_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, SOLUTION_DIR)

from common import greenmass, pobs  # noqa: E402

BASE_TRAIN = 0.3015
BASE_VAL = 0.3718
NB_G = 2  # g0 quantile bins

spec = importlib.util.spec_from_file_location("hmm", os.path.join(HERE, "run.py"))
hmm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hmm)

_orig_fit_params = hmm.fit_params
_orig_emission_llr = hmm.emission_llr

_G0_EDGES = None


def g0_edges():
    """g0 quantile edges over train tokens that the kgw channel scores."""
    global _G0_EDGES
    if _G0_EDGES is None:
        rows, gs = hmm.kgwrun.green_bits_for_split("train")
        g0map, _ = greenmass.load_greenmass("train")
        vals = []
        for r in rows:
            keep = hmm.kgwrun.dedup_keep(r["token_ids"])
            vals.append(g0map[r["document_id"]][keep])
        allg = np.concatenate(vals)
        _G0_EDGES = np.quantile(allg, np.linspace(0.0, 1.0, NB_G + 1))
    return _G0_EDGES


def load_split2(split):
    rows, gs = hmm.kgwrun.green_bits_for_split(split)
    pob = pobs.load_pobs(split, hmm.ENT_MODEL)
    g0map, _ = greenmass.load_greenmass(split)
    edges = hmm.p_edges()
    ge = g0_edges()
    obs_list = []
    for r, g in zip(rows, gs):
        o = hmm.doc_observations(
            r["token_ids"], g,
            pob.get(r["document_id"], np.ones(len(r["token_ids"]))), edges)
        g0 = g0map[r["document_id"]]
        o["gbin"] = np.clip(np.digitize(g0, ge) - 1, 0, NB_G - 1)
        obs_list.append(o)
    return rows, obs_list


def fit_params2(doc_list):
    P = _orig_fit_params(doc_list)
    kgw_cnt = np.ones((hmm.NB_H, NB_G, 2))   # wm cells
    q0_cnt = np.ones((hmm.NB_H, NB_G, 2))    # clean cells
    for obs, labels in doc_list:
        y = np.asarray(labels, int)
        k = obs["keep_k"] & (y == 0)
        np.add.at(q0_cnt, (obs["hbin"][k], obs["gbin"][k],
                           obs["g"][k].astype(int)), 1.0)
        for (i, j) in hmm.spans_of(y):
            fam = hmm.assign_family(obs, i, j)  # picks up the EM patch too
            if fam != "kgw":
                continue
            kk = obs["keep_k"][i:j]
            np.add.at(kgw_cnt, (obs["hbin"][i:j][kk], obs["gbin"][i:j][kk],
                                obs["g"][i:j][kk].astype(int)), 1.0)
    eps = 1e-3
    P["q1_kgw2d"] = np.clip(kgw_cnt[..., 1] / kgw_cnt.sum(-1), eps, 1 - eps)
    P["q0_kgw2d"] = np.clip(q0_cnt[..., 1] / q0_cnt.sum(-1), eps, 1 - eps)
    return P


def emission_llr2(obs, P):
    L = _orig_emission_llr(obs, P)
    if "q1_kgw2d" in P:
        hb, gb = obs["hbin"], obs["gbin"]
        q1 = P["q1_kgw2d"][hb, gb]
        q0 = P["q0_kgw2d"][hb, gb]
        g = obs["g"].astype(float)
        lk = g * np.log(q1 / q0) + (1 - g) * np.log((1 - q1) / (1 - q0))
        L[:, 3] = np.where(obs["keep_k"], lk, 0.0)
    return L


hmm.fit_params = fit_params2
hmm.emission_llr = emission_llr2


def main():
    print(f"=== kgw 2D emission: {hmm.N_PBINS} p-bins x {NB_G} g0-bins, "
          f"empirical per-cell q0/q1 ===")
    tr_rows, tr_obs = load_split2("train")
    va_rows, va_obs = load_split2("validation")

    P_tr = hmm.fit_params_em([(o, r["labels"]) for o, r in zip(tr_obs, tr_rows)])
    print("  q1 2D (rows=p-bin, cols=g0-bin):")
    print(np.round(P_tr["q1_kgw2d"], 3))
    print("  q0 2D (clean):")
    print(np.round(P_tr["q0_kgw2d"], 3))
    s_tr = hmm.score_docs(tr_obs, P_tr)
    s_va = hmm.score_docs(va_obs, P_tr)
    tpr_tr = hmm.pooled_tpr(s_tr, tr_rows)
    tpr_va = hmm.pooled_tpr(s_va, va_rows)
    print(f"  train {tpr_tr:.4f} ({tpr_tr - BASE_TRAIN:+.4f})   "
          f"val {tpr_va:.4f} ({tpr_va - BASE_VAL:+.4f})")

    if tpr_tr > BASE_TRAIN and tpr_va > BASE_VAL:
        print("  BOTH SPLITS UP -> refit train+val, write test scores")
        P_all = hmm.fit_params_em([(o, r["labels"]) for o, r in
                                   zip(tr_obs + va_obs,
                                       list(tr_rows) + list(va_rows))])
        te_rows, te_obs = load_split2("test")
        s_te = hmm.score_docs(te_obs, P_all)
        out = os.path.join(HERE, "scores_test_kgw2d.jsonl")
        hmm.write_scores(te_rows, s_te, out)
    else:
        print("  gate NOT passed -> no test scores written")


if __name__ == "__main__":
    main()
