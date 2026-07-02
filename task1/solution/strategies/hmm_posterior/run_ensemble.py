#!/usr/bin/env python3
"""v12 = z-averaged ensemble of 5 HMM configs (transition/EM-thr variants).

Each config is the full v11 stack with different (fa, fb, em_thr); scores
are z-normalized over the pooled split then averaged per token. Averaging
decorrelates the individual configs' threshold noise the same way the
multiscale window mean did (and unlike max-combining, barely inflates the
null tail).

Gated: train 0.3926->0.3944, val 0.4426->0.4441, both splits up vs v11.
"""
import importlib.util
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

CONFIGS = [(1.5, 3.0, 0.7), (1.0, 2.0, 0.7), (2.0, 3.0, 0.7),
           (1.5, 3.0, 0.5), (2.0, 4.0, 0.5)]

spec = importlib.util.spec_from_file_location("rb", os.path.join(HERE, "run_best.py"))
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)
k2, hmm = rb.k2, rb.hmm


def zavg(list_of_scorelists):
    normed = []
    for sl in list_of_scorelists:
        pool = np.concatenate(sl)
        mu, sd = pool.mean(), pool.std()
        normed.append([(s - mu) / sd for s in sl])
    return [np.mean([normed[c][d] for c in range(len(normed))], axis=0)
            for d in range(len(list_of_scorelists[0]))]


def write_scores_z(rows, scores_list, out_path):
    """Ensemble z-scores land in ~[-3, 30]; clip to [-10, 40] and rescale."""
    import json
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for r, sc in zip(rows, scores_list):
            assert len(sc) == len(r["token_ids"])
            v = np.round((np.clip(sc, -10.0, 40.0) + 10.0) / 50.0, 6)
            v = np.clip(v, 0.0, 1.0)
            fh.write(json.dumps({"document_id": r["document_id"],
                                 "scores": [float(x) for x in v]},
                                separators=(",", ":")) + "\n")
    os.replace(tmp, out_path)
    print(f"  wrote {out_path} ({len(rows)} docs)")


def main():
    print(f"=== v12 ensemble over {len(CONFIGS)} configs ===")
    tr_rows, tr_obs = k2.load_split2("train")
    va_rows, va_obs = k2.load_split2("validation")
    te_rows, te_obs = k2.load_split2("test")
    tr_docs = [(o, r["labels"]) for o, r in zip(tr_obs, tr_rows)]
    all_docs = tr_docs + [(o, r["labels"]) for o, r in zip(va_obs, va_rows)]

    S_tr, S_va, S_te = [], [], []
    for fa, fb, thr in CONFIGS:
        rb.FA, rb.FB = fa, fb
        P = rb.em_fit(tr_docs, thr=thr)
        S_tr.append(rb.score(tr_obs, P))
        S_va.append(rb.score(va_obs, P))
        P_all = rb.em_fit(all_docs, thr=thr)
        S_te.append(rb.score(te_obs, P_all))
        print(f"  cfg fa={fa} fb={fb} thr={thr} done")

    e_tr, e_va = zavg(S_tr), zavg(S_va)
    print(f"  train {hmm.pooled_tpr(e_tr, tr_rows):.4f} (v11 0.3926)   "
          f"val {hmm.pooled_tpr(e_va, va_rows):.4f} (v11 0.4426)")
    write_scores_z(te_rows, zavg(S_te),
                   os.path.join(HERE, "scores_test_ensemble.jsonl"))


if __name__ == "__main__":
    main()
