"""Confidence-gated swap: end-to-end offline gain (STRATEGY.md §5/§7).

On the replica (ground truth): sweep the cos_margin gate tau; swap recon->NN only where
margin>tau (else keep recon), 1-to-1 distinct. Report precision of swaps and the
resulting Hungarian-SSIM vs the current (no-swap) score. Then count how many REAL
recon slots exceed the chosen tau (projected number of real swaps).
"""
import os, sys
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "recon"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from recon import replica, lib
from lookup import discriminate as D


def distinct_assign(margin, nn, tau):
    """Greedy 1-to-1: take swaps with margin>tau, highest first, skip dup bank idx."""
    keep = {}; used = set()
    for p in margin.argsort(descending=True).tolist():
        if margin[p] <= tau:
            break
        j = int(nn[p])
        if j in used:
            continue
        used.add(j); keep[p] = j
    return keep


def eval_model(i, seed=0):
    recon, true_idx, faces = D.recon_for(i, seed=seed)
    nn, t1, mg = D.match(recon)
    cur = replica.hungarian_ssim(recon, faces)[0]
    # sweep tau
    best = None
    for tau in [0.02, 0.03, 0.05, 0.07, 0.10, 0.13, 0.16, 0.20]:
        keep = distinct_assign(mg, nn, tau)
        swapped = recon.clone()
        prec_hits = 0
        for p, j in keep.items():
            swapped[p] = torch.from_numpy(np.ascontiguousarray(D.BANK[j])).float().div(255)
            prec_hits += int(j == true_idx[p].item())
        score = replica.hungarian_ssim(swapped, faces)[0]
        prec = prec_hits / max(len(keep), 1)
        if best is None or score > best[1]:
            best = (tau, float(score), len(keep), prec)
    # real: count slots above best tau
    rr = D.real_recon(i)
    nn_r, t1_r, mg_r = D.match(rr)
    real_swaps = int((mg_r > best[0]).sum())
    return dict(model=i, current=float(cur), tau=best[0], swap_score=best[1],
                n_swap=best[2], precision=best[3], real_swaps=real_swaps)


def main():
    models = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["1", "4", "6", "8", "5", "12"])]
    print("Confidence-gated swap on the REPLICA (ground truth) + projected real swaps")
    print(f"{'model':<8}{'current':>9}{'tau*':>7}{'swap':>8}{'Δ':>8}{'#swap/128':>11}{'precision':>11}{'real#>tau':>11}")
    for i in models:
        r = eval_model(i)
        print(f"model{r['model']:<3}{r['current']:>9.3f}{r['tau']:>7.2f}{r['swap_score']:>8.3f}"
              f"{r['swap_score']-r['current']:>+8.3f}{r['n_swap']:>11}{r['precision']:>11.2f}{r['real_swaps']:>11}")


if __name__ == "__main__":
    main()
