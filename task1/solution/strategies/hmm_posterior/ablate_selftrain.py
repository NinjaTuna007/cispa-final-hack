#!/usr/bin/env python3
"""v12 candidate: transductive self-training (pseudo-labeled spans).

The emission tables are fit on 180 labeled docs; the kgw wm cells see only
~68 spans. Test has 1320 docs. Self-training: score unlabeled docs with
v11, extract high-confidence segments (per-token any-wm posterior > POST_THR
for >= MIN_LEN consecutive tokens), assign each segment the family with max
mean posterior, and add those segments as pseudo-spans to the emission fit.

HONEST GATE: fit on train (labels) -> pseudo-label val (NO labels used) ->
refit train+val-pseudo -> eval val WITH labels. Both train and val must
beat v11 (0.3926 / 0.4426). The test pass then uses train+val labeled +
test pseudo-spans, mirroring the gated procedure.
"""
import importlib.util
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

BASE_TRAIN, BASE_VAL = 0.3926, 0.4426
POST_THR = 0.99
MIN_LEN = 40

spec = importlib.util.spec_from_file_location("rb", os.path.join(HERE, "run_best.py"))
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)
k2, hmm = rb.k2, rb.hmm


def pseudo_spans(obs_list, P):
    """[(obs, pseudo_labels)] from high-confidence posterior segments."""
    Q = dict(P)
    Q["a"] = {k: min(v * rb.FA, 0.02) for k, v in P["a"].items()}
    Q["b"] = {k: min(v * rb.FB, 0.5) for k, v in P["b"].items()}
    logA = hmm.transition_matrix(Q)
    lpi = rb._log_pi(P)
    out, n_spans, fam_counts = [], 0, {}
    for obs in obs_list:
        L = hmm.emission_llr(obs, Q)
        post = hmm._full_posterior(L, logA, lpi)
        wm = post[:, 1:].sum(axis=1)
        y = np.zeros(obs["n"], dtype=int)
        fam_of = {}
        i = 0
        while i < obs["n"]:
            if wm[i] > POST_THR:
                j = i
                while j < obs["n"] and wm[j] > POST_THR:
                    j += 1
                if j - i >= MIN_LEN:
                    pf = post[i:j, 1:].mean(axis=0)
                    fam = hmm.STATES[1 + int(np.argmax(pf))]
                    y[i:j] = 1
                    fam_of[(i, j)] = fam
                    n_spans += 1
                    fam_counts[fam] = fam_counts.get(fam, 0) + 1
                i = j
            else:
                i += 1
        out.append((obs, y, fam_of))
    print(f"  pseudo: {n_spans} spans, {fam_counts}")
    return out


def fit_with_pseudo(labeled, pseudo, thr=rb.EM_THR):
    """em_fit over labeled docs + pseudo docs whose family is FIXED."""
    fixed = {}
    pseudo_docs = []
    for obs, y, fam_of in pseudo:
        pseudo_docs.append((obs, y))
        for (i, j), fam in fam_of.items():
            fixed[(id(obs), i, j)] = fam

    orig = hmm.assign_family

    def assign(obs, i, j):
        key = (id(obs), i, j)
        if key in fixed:
            return fixed[key]
        return orig(obs, i, j)

    hmm.assign_family = assign
    try:
        # inline em_fit so the EM absorption also runs under the patch
        docs = labeled + pseudo_docs
        P0 = hmm.fit_params(docs)
        logA = hmm.transition_matrix(P0)
        lpi = rb._log_pi(P0)

        def em_assign(obs, i, j):
            fam = assign(obs, i, j)
            if fam != "unknown":
                return fam
            L = hmm.emission_llr(obs, P0)
            pf = hmm._full_posterior(L, logA, lpi)[i:j].mean(axis=0)
            kk = int(np.argmax(pf[1:])) + 1
            return hmm.STATES[kk] if pf[kk] > thr else "unknown"

        hmm.assign_family = em_assign
        return hmm.fit_params(docs)
    finally:
        hmm.assign_family = orig


def main():
    print(f"=== v12 candidate: self-training (post>{POST_THR}, len>={MIN_LEN}) ===")
    tr_rows, tr_obs = k2.load_split2("train")
    va_rows, va_obs = k2.load_split2("validation")
    tr_docs = [(o, r["labels"]) for o, r in zip(tr_obs, tr_rows)]

    print("fit train-only (v11 baseline params)")
    P0 = rb.em_fit(tr_docs)
    print("pseudo-label val (labels NOT used)")
    ps_va = pseudo_spans(va_obs, P0)
    P1 = fit_with_pseudo(tr_docs, ps_va)
    t = hmm.pooled_tpr(rb.score(tr_obs, P1), tr_rows)
    v = hmm.pooled_tpr(rb.score(va_obs, P1), va_rows)
    print(f"  train {t:.4f} ({t-BASE_TRAIN:+.4f})   val {v:.4f} ({v-BASE_VAL:+.4f})")

    if t > BASE_TRAIN and v > BASE_VAL:
        print("  BOTH SPLITS UP -> test pass (train+val labeled + test pseudo)")
        va_docs = [(o, r["labels"]) for o, r in zip(va_obs, va_rows)]
        P_all = rb.em_fit(tr_docs + va_docs)
        te_rows, te_obs = k2.load_split2("test")
        ps_te = pseudo_spans(te_obs, P_all)
        P_te = fit_with_pseudo(tr_docs + va_docs, ps_te)
        s_te = rb.score(te_obs, P_te)
        hmm.write_scores(te_rows, s_te,
                         os.path.join(HERE, "scores_test_selftrain.jsonl"))
    else:
        print("  gate NOT passed -> no test scores written")


if __name__ == "__main__":
    main()
