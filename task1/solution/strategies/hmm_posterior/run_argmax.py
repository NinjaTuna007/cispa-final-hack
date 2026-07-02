#!/usr/bin/env python3
"""v15: argmax-consistency (margin) emission channels + revived mixed state.

THE GAP THIS CLOSES: Gumbel-max generation is x_t = argmax_v log(R_v)/p_v.
Every prior detector (ours and the paper's) scored only the OBSERVED
token's R. But under the watermark the losing candidates carry evidence
too: they must all have scored BELOW the winner. With top-K candidate
probabilities from the 7B generator (common/topk_cache/) and the bit-exact
PRF, we compute per token
    margin = score(observed) - max_{v != observed} score(v)
per key (gumbel, textseal A/B). Measured on train spans, the margin
separates EVERYTHING including the previously "structurally undetectable"
unknown pool (median mg_g: clean +0.81, unknown +5.81, gumbel +2.00).

Model: the v11 stack + three changes:
  1. gumbel state emission += LLR of binned (p-bin x margin) mg_g density;
  2. textseal state emission += same for mg_ts (max over the two keys);
  3. 6th state 'mixed', fit on EM-residual unknown spans, emitting BOTH
     margin channels (its channels were silent before — that's why the
     first mixed attempt failed; margins give it a voice).

Protocol: fit train -> val sanity; refit train+val -> test scores. Per the
evening decision, the leaderboard arbitrates (val is small).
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

# margin histogram bins (shared for mg_g and mg_ts)
MG_EDGES = np.array([-np.inf, -20, -8, -3, -1, -0.3, 0.0,
                     0.3, 1, 2, 4, 8, 16, 32, np.inf])
NB_MG = len(MG_EDGES) - 1
MIXED = True

# extend state space: {clean, gumbel, textseal, kgw, unigram, mixed}
if MIXED and "mixed" not in hmm.STATES:
    hmm.STATES.append("mixed")
    hmm.NF = len(hmm.STATES)


def attach_margins(split, rows, obs_list):
    ids_map, p_map = am.load_topk(split)
    for r, o in zip(rows, obs_list):
        d = r["document_id"]
        f = am.doc_argmax_features(r["token_ids"], ids_map[d], p_map[d])
        o["bg"] = np.clip(np.digitize(f["mg_g"], MG_EDGES) - 1, 0, NB_MG - 1)
        o["bt"] = np.clip(np.digitize(f["mg_ts"], MG_EDGES) - 1, 0, NB_MG - 1)


_orig_fit = hmm.fit_params
_orig_em = hmm.emission_llr


def fit_params_am(doc_list):
    P = _orig_fit(doc_list)
    NBH = hmm.NB_H
    # margin histograms: [pbin, mgbin] with +1 pseudocounts
    h_cl_g = np.ones((NBH, NB_MG)); h_cl_t = np.ones((NBH, NB_MG))
    h_gum = np.ones((NBH, NB_MG)); h_ts = np.ones((NBH, NB_MG))
    h_mx_g = np.ones((NBH, NB_MG)); h_mx_t = np.ones((NBH, NB_MG))
    mx_lens, n_mx, n_clean = [], 0, 0
    for obs, labels in doc_list:
        y = np.asarray(labels, int)
        n_clean += int((y == 0).sum())
        m = y == 0
        np.add.at(h_cl_g, (obs["hbin"][m], obs["bg"][m]), 1.0)
        np.add.at(h_cl_t, (obs["hbin"][m], obs["bt"][m]), 1.0)
        for (i, j) in hmm.spans_of(y):
            fam = hmm.assign_family(obs, i, j)
            hb = obs["hbin"][i:j]
            if fam == "gumbel":
                np.add.at(h_gum, (hb, obs["bg"][i:j]), 1.0)
            elif fam == "textseal":
                np.add.at(h_ts, (hb, obs["bt"][i:j]), 1.0)
            elif fam in ("unknown", "mixed") and MIXED:
                np.add.at(h_mx_g, (hb, obs["bg"][i:j]), 1.0)
                np.add.at(h_mx_t, (hb, obs["bt"][i:j]), 1.0)
                n_mx += 1
                mx_lens.append(j - i)
    def _llr(h_wm, h_cl):
        pw = h_wm / h_wm.sum(axis=1, keepdims=True)
        pc = h_cl / h_cl.sum(axis=1, keepdims=True)
        return np.log(pw / pc)
    P["mgL_gum"] = _llr(h_gum, h_cl_g)
    P["mgL_ts"] = _llr(h_ts, h_cl_t)
    if MIXED:
        P["mgL_mx_g"] = _llr(h_mx_g, h_cl_g)
        P["mgL_mx_t"] = _llr(h_mx_t, h_cl_t)
        P["a"]["mixed"] = max(n_mx, 0.5) / max(n_clean, 1)
        P["b"]["mixed"] = 1.0 / max(np.mean(mx_lens) if mx_lens else 80.0, 5.0)
        P["n_spans"]["mixed"] = n_mx
    return P


def emission_llr_am(obs, P):
    L = _orig_em(obs, P)          # cols 0..4 (+ col 5 zeros if MIXED)
    if "mgL_gum" not in P:
        return L
    hb = obs["hbin"]
    L[:, 1] = L[:, 1] + P["mgL_gum"][hb, obs["bg"]]
    L[:, 2] = L[:, 2] + P["mgL_ts"][hb, obs["bt"]]
    if MIXED and "mgL_mx_g" in P and L.shape[1] > 5:
        L[:, 5] = (P["mgL_mx_g"][hb, obs["bg"]]
                   + P["mgL_mx_t"][hb, obs["bt"]])
    return L


hmm.fit_params = fit_params_am
hmm.emission_llr = emission_llr_am


def load_split_am(split):
    rows, obs_list = k2.load_split2(split)
    attach_margins(split, rows, obs_list)
    return rows, obs_list


def main():
    print(f"=== v15: argmax-margin emissions (+mixed={MIXED}) on the v11 stack ===")
    tr_rows, tr_obs = load_split_am("train")
    va_rows, va_obs = load_split_am("validation")
    tr_docs = [(o, r["labels"]) for o, r in zip(tr_obs, tr_rows)]

    P = rb.em_fit(tr_docs)
    if MIXED:
        print("  spans:", P["n_spans"])
    t = hmm.pooled_tpr(rb.score(tr_obs, P), tr_rows)
    v = hmm.pooled_tpr(rb.score(va_obs, P), va_rows)
    print(f"  train {t:.4f} (v11 0.3926)   val {v:.4f} (v11 0.4426, v13 0.4447)")

    print("refit train+val -> test scores")
    all_docs = tr_docs + [(o, r["labels"]) for o, r in zip(va_obs, va_rows)]
    P_all = rb.em_fit(all_docs)
    te_rows, te_obs = load_split_am("test")
    s_te = rb.score(te_obs, P_all)
    hmm.write_scores(te_rows, s_te,
                     os.path.join(HERE, "scores_test_argmax.jsonl"))


if __name__ == "__main__":
    main()
