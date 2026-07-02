#!/usr/bin/env python3
"""Exploration: reproduce baseline val TPR + inspect precomputed entropy.

GPU-free. Loads only cached npz entropies + the exact PRF from the original
textseal_gumbel detector. Nothing here is a deliverable; it validates
assumptions before building the entropy-weighted detector.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOLUTION_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))       # task1/solution
BASE_DIR = os.path.join(SOLUTION_DIR, "strategies", "textseal_gumbel")
sys.path.insert(0, SOLUTION_DIR)
sys.path.insert(0, BASE_DIR)

import wm_detect as wd                       # noqa: E402  (original detector)
from common import data, metric, entropy     # noqa: E402

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def pooled_tpr(zs, ys, fpr=0.001):
    return metric.tpr_at_fpr(np.concatenate(zs), np.concatenate(ys), fpr)


def main():
    va = data.load("validation")
    H_val = entropy.load_entropy("validation", MODEL)

    # 1) reproduce baseline combined_z val TPR (expect ~0.2336)
    zs, ys = [], []
    for r in va:
        zs.append(wd.combined_z(r["token_ids"]))
        ys.append(np.asarray(r["labels"], dtype=int))
    print(f"baseline combined_z  val TPR@0.1%FPR = {pooled_tpr(zs, ys):.4f}")

    # 2) entropy alignment + coverage checks
    ndocs = len(va)
    keyed = sum(1 for r in va if r["document_id"] in H_val)
    len_ok = all(len(H_val[r["document_id"]]) == len(r["token_ids"])
                 for r in va if r["document_id"] in H_val)
    print(f"entropy: {keyed}/{ndocs} docs keyed, lengths match = {len_ok}")

    # 3) global entropy stats + pos/neg separation (pooled over novel tokens)
    allH, allY = [], []
    novelH, novelY = [], []
    for r in va:
        h = np.asarray(H_val[r["document_id"]], dtype=np.float64)
        y = np.asarray(r["labels"], dtype=int)
        allH.append(h); allY.append(y)
        m = wd.novelty_mask(r["token_ids"], wd.GUMBEL_NGRAM, "v2")
        novelH.append(h[m]); novelY.append(y[m])
    allH = np.concatenate(allH); allY = np.concatenate(allY)
    novelH = np.concatenate(novelH); novelY = np.concatenate(novelY)
    print(f"\nH global: min={allH.min():.3f} max={allH.max():.3f} "
          f"mean={allH.mean():.3f} median={np.median(allH):.3f}")
    for q in (1, 5, 10, 25, 50, 75, 90, 99):
        print(f"  p{q:>2} = {np.percentile(allH, q):.3f}")
    print(f"\nall tokens : H|pos={allH[allY==1].mean():.3f}  "
          f"H|neg={allH[allY==0].mean():.3f}")
    print(f"novel(gum) : H|pos={novelH[novelY==1].mean():.3f}  "
          f"H|neg={novelH[novelY==0].mean():.3f}  "
          f"(n_novel={len(novelH)}, pos={novelY.mean():.1%})")

    # 4) correlation of H with the per-token gumbel score s (on watermarked
    #    novel tokens): does higher entropy => stronger signal?
    sPos, hPos = [], []
    for r in va:
        s = wd.raw_gumbel(r["token_ids"])
        h = np.asarray(H_val[r["document_id"]], dtype=np.float64)
        y = np.asarray(r["labels"], dtype=int)
        m = wd.novelty_mask(r["token_ids"], wd.GUMBEL_NGRAM, "v2") & (y == 1)
        sPos.append(s[m]); hPos.append(h[m])
    sPos = np.concatenate(sPos); hPos = np.concatenate(hPos)
    # bin s by entropy quartile among positives
    qs = np.percentile(hPos, [25, 50, 75])
    for name, lo, hi in [("Q1", -np.inf, qs[0]), ("Q2", qs[0], qs[1]),
                         ("Q3", qs[1], qs[2]), ("Q4", qs[2], np.inf)]:
        mm = (hPos > lo) & (hPos <= hi)
        print(f"  pos novel gumbel s  {name} (H in ({lo:.2f},{hi:.2f}]): "
              f"mean s = {sPos[mm].mean():.3f}  n={mm.sum()}")
    print(f"  overall pos novel gumbel s mean = {sPos.mean():.3f} "
          f"(H0 mean=1.0)")


if __name__ == "__main__":
    main()
