#!/usr/bin/env python3
"""v16: CUSUM boundary trimming — attack the FP halo directly.

MEASURED GAP: at the val operating point (51 FP budget), 86% of false
positives sit within 10 tokens of a TRUE span boundary — posterior halo.
Every halo FP occupies a budget slot that would otherwise lower the global
threshold and lift recall everywhere.

FIX: hard-segment the posterior (log-odds > 0), identify each segment's
family, then relocate each boundary with a CUSUM change-point statistic on
that family's per-token unmasked LLR within a +/-W window: the true
boundary maximizes the one-sided cumulative sum (LLR has positive mean
inside the span, negative outside). Tokens the CUSUM moves OUTSIDE the
segment get a fixed log-odds demotion D.

Stacks on the v13 count-augmented scorer. Leaderboard arbitrates (val is
small); train/val reported as sanity.
"""
import importlib.util
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

W = 16          # boundary search half-window
D = 8.0         # log-odds demotion for trimmed tokens
SEG_THR = 0.0   # segment definition on log-odds

spec = importlib.util.spec_from_file_location("rb", os.path.join(HERE, "run_best.py"))
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)
k2, hmm = rb.k2, rb.hmm

spec2 = importlib.util.spec_from_file_location("cp", os.path.join(HERE, "ablate_countprior.py"))
cp = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(cp)
cp.rb, cp.k2, cp.hmm = rb, k2, hmm


def refine_start(llr, seg_s, seg_e, n):
    """Best start position in [seg_s-W, min(seg_s+W, seg_e)]: maximize
    sum(llr[s:anchor]) where anchor = min(seg_s + 2W, seg_e)."""
    lo = max(0, seg_s - W)
    hi = min(seg_s + W, seg_e - 1)
    anchor = min(seg_s + 2 * W, seg_e)
    cs = np.concatenate([[0.0], np.cumsum(llr[lo:anchor])])
    # sum llr[s:anchor] = cs[anchor-lo] - cs[s-lo]; maximize over s
    s_range = np.arange(lo, hi + 1)
    vals = cs[anchor - lo] - cs[s_range - lo]
    return int(s_range[np.argmax(vals)])


def refine_end(llr, seg_s, seg_e, n):
    lo = max(seg_e - W, seg_s + 1)
    hi = min(seg_e + W, n)
    anchor = max(seg_e - 2 * W, seg_s)
    cs = np.concatenate([[0.0], np.cumsum(llr[anchor:hi])])
    e_range = np.arange(lo, hi + 1)
    vals = cs[e_range - anchor]
    return int(e_range[np.argmax(vals)])


def trim_scores(obs, P, lo_scores):
    """Returns trimmed copy of lo_scores."""
    s = lo_scores.copy()
    n = len(s)
    Lb = rb.bonus_llr_all(obs, P)          # unmasked channel LLRs
    above = s > SEG_THR
    i = 0
    while i < n:
        if not above[i]:
            i += 1
            continue
        j = i
        while j < n and above[j]:
            j += 1
        if j - i >= 8:
            fam_idx = 1 + int(np.argmax(Lb[i:j, 1:].sum(axis=0)))
            llr = Lb[:, fam_idx]
            s_star = refine_start(llr, i, j, n)
            e_star = refine_end(llr, i, j, n)
            if s_star > i:
                s[i:s_star] -= D
            if e_star < j:
                s[e_star:j] -= D
        i = j
    return s


def main():
    print(f"=== v16: CUSUM boundary trim (W={W}, D={D}) on v13 count scorer ===")
    tr_rows, tr_obs = k2.load_split2("train")
    va_rows, va_obs = k2.load_split2("validation")
    tr_docs = [(o, r["labels"]) for o, r in zip(tr_obs, tr_rows)]

    P = rb.em_fit(tr_docs)
    lcp = np.log(cp.count_prior(tr_docs))
    s_tr = cp.score_count(tr_obs, P, lcp)
    s_va = cp.score_count(va_obs, P, lcp)
    t0 = hmm.pooled_tpr(s_tr, tr_rows)
    v0 = hmm.pooled_tpr(s_va, va_rows)
    s_tr2 = [trim_scores(o, P, s) for o, s in zip(tr_obs, s_tr)]
    s_va2 = [trim_scores(o, P, s) for o, s in zip(va_obs, s_va)]
    t1 = hmm.pooled_tpr(s_tr2, tr_rows)
    v1 = hmm.pooled_tpr(s_va2, va_rows)
    print(f"  train {t0:.4f} -> {t1:.4f} ({t1-t0:+.4f})")
    print(f"  val   {v0:.4f} -> {v1:.4f} ({v1-v0:+.4f})")

    if os.environ.get("V16_TEST", "0") == "1":
        print("refit train+val -> test scores")
        all_docs = tr_docs + [(o, r["labels"]) for o, r in zip(va_obs, va_rows)]
        P_all = rb.em_fit(all_docs)
        lcp_all = np.log(cp.count_prior(all_docs))
        te_rows, te_obs = k2.load_split2("test")
        s_te = cp.score_count(te_obs, P_all, lcp_all)
        s_te2 = [trim_scores(o, P_all, s) for o, s in zip(te_obs, s_te)]
        hmm.write_scores(te_rows, s_te2,
                         os.path.join(HERE, "scores_test_trim.jsonl"))


if __name__ == "__main__":
    main()
