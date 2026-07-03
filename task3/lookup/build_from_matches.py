"""Consume /matches.pt (full-bank top-K indices from Modal) -> SSIM-rerank locally ->
monotonic-ADD swaps over v19 base -> submission_fullbank.pt.
"""
import os, sys, argparse
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "recon"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from recon import lib
from lookup import discriminate as D, build_swap as B

HERE = os.path.dirname(__file__)
BANK = D.BANK


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", default=os.path.join(HERE, "_matches.pt"))
    ap.add_argument("--queries", default=os.path.join(HERE, "_queries.pt"))
    ap.add_argument("--base", default=os.path.join(HERE, "submission_lookup_v19.pt"))
    ap.add_argument("--tau", type=float, default=0.55)   # min SSIM conf to swap
    ap.add_argument("--models", default="1,4,6,8,2,5,10,12")
    ap.add_argument("--out", default=os.path.join(HERE, "submission_fullbank.pt"))
    a = ap.parse_args()
    matches = torch.load(a.matches, weights_only=False)
    Q = torch.load(a.queries, weights_only=False)
    base = torch.load(a.base, weights_only=False)
    models = [int(x) for x in a.models.split(",")]
    out = {k: v.clone().float() for k, v in base.items()}
    info = []
    for i in models:
        base_i = base[f"model{i}"].clamp(0, 1).float()
        recons = Q[i].float()                    # (2,128,3,64,64)
        idxsets = matches[i]                     # list of (128,TOPK)
        picks = {}
        for v in range(len(idxsets)):
            q = recons[v]                        # (128,3,64,64)
            idx = idxsets[v]                     # (128,TOPK)
            for p in range(q.shape[0]):
                cand = torch.stack([B.bankimg(int(j)) for j in idx[p]])   # (TOPK,3,64,64)
                S = lib.ssim_matrix(cand, q[p:p + 1]).squeeze(1)          # (TOPK,)
                k = int(S.argmax()); conf = float(S[k])
                if conf >= a.tau:
                    j = int(idx[p, k]); picks[j] = max(picks.get(j, 0.0), conf)
        if not picks:
            info.append(f"m{i}+0"); continue
        chosen = list(picks.keys())
        C = torch.stack([B.bankimg(j) for j in chosen])
        S = lib.ssim_matrix(C, base_i)
        novel = [k for k in range(len(chosen)) if S[k].max() <= 0.97]
        if not novel:
            info.append(f"m{i}+0"); continue
        if len(novel) > 128:
            novel = sorted(novel, key=lambda k: -picks[chosen[k]])[:128]
        Cn = C[novel]
        redund = lib.ssim_matrix(Cn, base_i).max(0).values
        K = len(novel)
        drop = set(redund.argsort(descending=True)[:K].tolist())
        kept = [s for s in range(128) if s not in drop]
        out[f"model{i}"] = torch.cat([base_i[kept], Cn], 0).clamp(0, 1).float()
        info.append(f"m{i}+{K}")
    for k, v in out.items():
        assert tuple(v.shape) == (128, 3, 64, 64) and v.min() >= 0 and v.max() <= 1 and torch.isfinite(v).all()
    torch.save(out, a.out)
    print(f"tau={a.tau}: {' '.join(info)} -> {os.path.basename(a.out)}", flush=True)


if __name__ == "__main__":
    main()
