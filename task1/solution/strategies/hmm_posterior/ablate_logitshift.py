#!/usr/bin/env python3
"""v12 candidate: continuous-g0 kgw emission via fitted logit shifts.

The 2D (p-bin x 2 g0-bin) emission quantizes g0 brutally; the raw analytic
form (q0=g0, q1=exact delta-shift) died from fp16-vs-generation logit
mismatch. Middle path: keep g0 CONTINUOUS but fit the calibration —
    P(green | clean, p-bin h) = sigmoid(logit(g0) + c_h)
    P(green | kgw,   p-bin h) = sigmoid(logit(g0) + d_h)
c_h absorbs the fp16/proxy bias (should be ~0 if g0 were exact), d_h is the
empirical delta (analytic value log-odds shift = delta = 1.5). One scalar
per p-bin per class, MLE via Newton on abundant data. Emission LLR then
uses every token's actual g0 instead of its bin midpoint.

Gate: BOTH train > 0.3926 and val > 0.4426 (v11, id 586, public 0.3892).
"""
import importlib.util
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

BASE_TRAIN, BASE_VAL = 0.3926, 0.4426

spec = importlib.util.spec_from_file_location("rb", os.path.join(HERE, "run_best.py"))
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)
k2, hmm = rb.k2, rb.hmm


def _logit(x):
    x = np.clip(x, 1e-4, 1 - 1e-4)
    return np.log(x / (1 - x))


def fit_shift(l0, y, iters=30):
    """MLE of s in P(y=1)=sigmoid(l0+s) (1-D Newton, concave)."""
    s = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(l0 + s)))
        g = float((y - p).sum())
        h = float((p * (1 - p)).sum())
        if h < 1e-9:
            break
        step = g / h
        s += step
        if abs(step) < 1e-8:
            break
    return s


_orig_fit = hmm.fit_params
_orig_em = hmm.emission_llr


def fit_params_ls(doc_list):
    P = _orig_fit(doc_list)   # keeps 2D tables for the EM pass compat
    NB = hmm.NB_H
    c = np.zeros(NB)
    d = np.full(NB, 1.5)      # analytic prior if a bin has no kgw data
    l0_cl = [[] for _ in range(NB)]; y_cl = [[] for _ in range(NB)]
    l0_wm = [[] for _ in range(NB)]; y_wm = [[] for _ in range(NB)]
    for obs, labels in doc_list:
        y = np.asarray(labels, int)
        l0 = _logit(obs["g0c"])
        kk = obs["keep_k"] & (y == 0)
        for h in range(NB):
            m = kk & (obs["hbin"] == h)
            if m.any():
                l0_cl[h].append(l0[m]); y_cl[h].append(obs["g"][m])
        for (i, j) in hmm.spans_of(y):
            if hmm.assign_family(obs, i, j) != "kgw":
                continue
            kk2 = obs["keep_k"][i:j]
            hb = obs["hbin"][i:j][kk2]
            lw = l0[i:j][kk2]; gw = obs["g"][i:j][kk2]
            for h in range(NB):
                m = hb == h
                if m.any():
                    l0_wm[h].append(lw[m]); y_wm[h].append(gw[m])
    for h in range(NB):
        if l0_cl[h]:
            c[h] = fit_shift(np.concatenate(l0_cl[h]),
                             np.concatenate(y_cl[h]).astype(float))
        if l0_wm[h] and sum(len(a) for a in l0_wm[h]) >= 50:
            d[h] = fit_shift(np.concatenate(l0_wm[h]),
                             np.concatenate(y_wm[h]).astype(float))
        else:
            d[h] = c[h] + 1.5   # analytic delta on top of the clean bias
    P["ls_c"], P["ls_d"] = c, d
    return P


def emission_llr_ls(obs, P):
    L = _orig_em(obs, P)
    if "ls_c" in P:
        hb = obs["hbin"]
        l0 = _logit(obs["g0c"])
        q0 = 1.0 / (1.0 + np.exp(-(l0 + P["ls_c"][hb])))
        q1 = 1.0 / (1.0 + np.exp(-(l0 + P["ls_d"][hb])))
        q0 = np.clip(q0, 1e-4, 1 - 1e-4)
        q1 = np.clip(q1, 1e-4, 1 - 1e-4)
        g = obs["g"].astype(float)
        lk = g * np.log(q1 / q0) + (1 - g) * np.log((1 - q1) / (1 - q0))
        L[:, 3] = np.where(obs["keep_k"], lk, 0.0)
    return L


def load_split_ls(split):
    rows, obs_list = k2.load_split2(split)
    g0map, _ = k2.greenmass.load_greenmass(split)
    for r, o in zip(rows, obs_list):
        o["g0c"] = g0map[r["document_id"]].astype(float)
    return rows, obs_list


hmm.fit_params = fit_params_ls
hmm.emission_llr = emission_llr_ls


def main():
    print("=== v12 candidate: continuous-g0 kgw emission, fitted logit shifts ===")
    tr_rows, tr_obs = load_split_ls("train")
    va_rows, va_obs = load_split_ls("validation")

    P = rb.em_fit([(o, r["labels"]) for o, r in zip(tr_obs, tr_rows)])
    print("  c (clean bias per p-bin):", np.round(P["ls_c"], 3))
    print("  d (wm shift per p-bin):  ", np.round(P["ls_d"], 3))
    print("  d-c (empirical delta):   ", np.round(P["ls_d"] - P["ls_c"], 3))
    t = hmm.pooled_tpr(rb.score(tr_obs, P), tr_rows)
    v = hmm.pooled_tpr(rb.score(va_obs, P), va_rows)
    print(f"  train {t:.4f} ({t-BASE_TRAIN:+.4f})   val {v:.4f} ({v-BASE_VAL:+.4f})")

    if t > BASE_TRAIN and v > BASE_VAL:
        print("  BOTH SPLITS UP -> refit train+val, write test scores")
        P_all = rb.em_fit([(o, r["labels"]) for o, r in
                           zip(tr_obs + va_obs, list(tr_rows) + list(va_rows))])
        te_rows, te_obs = load_split_ls("test")
        s_te = rb.score(te_obs, P_all)
        hmm.write_scores(te_rows, s_te,
                         os.path.join(HERE, "scores_test_ls.jsonl"))
    else:
        print("  gate NOT passed -> no test scores written")


if __name__ == "__main__":
    main()
