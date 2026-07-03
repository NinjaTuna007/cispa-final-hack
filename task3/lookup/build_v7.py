"""Build submission_lookup_v7.pt: widen the cosine shortlist (topk 32 -> 512) and
monotonic-ADD the newly-found confident swaps on top of v6.

The deployed v6 matcher used topk=32. The recall probe showed the shortlist ceiling rises
with topk (esp. the floored/weak models 2,5,10,12), and recall@1 after SSIM re-rank rises
too (model1 0.45->0.52). Widening topk keeps the gate signal (cos top1-top2 margin)
IDENTICAL, so the same per-model tau stays valid; we only surface MORE correct originals.

Monotonic-add: base = v6. Per eligible model, run cos@512 on both queries (raw analytic +
refined), gate at tau, keep only bank picks NOT already in v6 (SSIM<0.97 to every base slot),
and displace the most-redundant base slots. Only adds gated-confident originals -> can't regress
in expectation. Floored models (2,5,10,12): low bar (~0.45), aggressive tau.
"""
import os, sys, argparse
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "recon"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from recon import lib
from lookup import discriminate as D, build_swap as B

HERE = os.path.dirname(__file__)
TOPK = 512
# per-model cos_margin gate (floored/low-refined -> lower/aggressive; crisp -> higher/precise)
TAU = {1: 0.12, 4: 0.12, 6: 0.12, 8: 0.12, 12: 0.10, 5: 0.06, 10: 0.05, 2: 0.04}


def cos_picks(i, tau):
    picks = {}
    for q in (D.real_recon(i), B._ens(i)):
        nn, mg = B.match_rerank(q, topk=TOPK)
        for p, j in B.gate(nn, mg, tau):
            picks[j] = max(picks.get(j, 0.0), float(mg[p]))
    return picks


def build_model(i, base_i):
    picks = cos_picks(i, TAU[i])
    if not picks:
        return base_i.clone(), 0, 0
    chosen = list(picks.keys())
    C = torch.stack([B.bankimg(j) for j in chosen])
    base = base_i.clamp(0, 1).float()
    S = lib.ssim_matrix(C, base)                              # (K,128)
    novel = [k for k in range(len(chosen)) if S[k].max() <= 0.97]   # not already in base
    if not novel:
        return base_i.clone(), 0, len(chosen)
    Cn = C[novel]
    redund = lib.ssim_matrix(Cn, base).max(0).values         # base slots best covered by a novel pick
    K = len(novel)
    drop = set(redund.argsort(descending=True)[:K].tolist())
    kept = [s for s in range(128) if s not in drop]
    new = torch.cat([base[kept], Cn], 0).clamp(0, 1).float()
    return new, K, len(chosen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(HERE, "submission_lookup_v6.pt"))
    ap.add_argument("--out", default=os.path.join(HERE, "submission_lookup_v7.pt"))
    ap.add_argument("--models", default="1,4,5,6,8,10,12,2")
    a = ap.parse_args()
    base = torch.load(a.base, weights_only=False)
    out = {k: v.clone().float() for k, v in base.items()}
    for i in [int(x) for x in a.models.split(",")]:
        new, K, tot = build_model(i, base[f"model{i}"].float())
        out[f"model{i}"] = new
        print(f"model{i}: +{K} NEW cos@{TOPK} swaps (of {tot} confident picks)", flush=True)
    torch.save(out, a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
