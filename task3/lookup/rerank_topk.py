"""Does widening the cosine shortlist topk raise END-TO-END recall@1 (after SSIM re-rank)?

The recall_probe showed cos shortlist CEILING rises with topk (32->512). But more candidates
= more distractors for the SSIM re-rank. Here we measure recall@1 = (SSIM-rerank NN == true)
for each topk, so we can pick the topk that actually converts to correct swaps.
"""
import os, sys
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "recon"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from recon import lib
from lookup import discriminate as D

BANK = D.BANK
M = BANK.shape[0]


def lp(x, k):
    y = F.interpolate(x, size=(k, k), mode="area").reshape(x.shape[0], -1)
    y = y - y.mean(1, keepdim=True)
    return y / (y.std(1, keepdim=True) + 1e-6)


def topk_vi(recons, k, topk, chunk=16384):
    """Return (values, idx) of the cosine top-`topk`, SORTED descending by cosine."""
    P = recons.shape[0]; rv = lp(recons, k)
    tv = torch.full((P, topk), -1e9); ti = torch.zeros((P, topk), dtype=torch.long)
    for s in range(0, M, chunk):
        e = min(s + chunk, M)
        bc = torch.from_numpy(np.ascontiguousarray(BANK[s:e])).float().div_(255)
        sim = rv @ lp(bc, k).t()
        cat = torch.cat([tv, sim], 1); cati = torch.cat([ti, torch.arange(s, e).expand(P, -1)], 1)
        v, ii = cat.topk(topk, 1); tv, ti = v, torch.gather(cati, 1, ii)
    order = tv.argsort(dim=1, descending=True)
    return torch.gather(tv, 1, order), torch.gather(ti, 1, order)


def rerank_recall(recons, true, ti):
    """SSIM re-rank the shortlist ti; return recall@1."""
    hit = 0
    for p in range(recons.shape[0]):
        cand = torch.from_numpy(np.ascontiguousarray(BANK[ti[p].numpy()])).float().div_(255)
        s = lib.ssim_matrix(recons[p:p + 1], cand)[0]
        hit += int(ti[p][s.argmax()].item() == true[p].item())
    return hit / recons.shape[0]


def main():
    models = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["1", "4", "6", "8", "5", "12", "10", "2"])]
    k = int(os.environ.get("LPK", "24"))
    topks = [32, 128, 512, 1024]
    print(f"recall@1 (cosine@k{k} shortlist -> SSIM re-rank) vs shortlist topk")
    print(f"{'model':<8}" + "".join(f"{'tk=' + str(t):>9}" for t in topks))
    for i in models:
        recon, true, _ = D.recon_for(i)
        row = f"model{i:<3}"
        _, big = topk_vi(recon, k, max(topks))     # one full-bank pass, sorted desc
        for t in topks:
            ti = big[:, :t]                          # top-t by cosine
            row += f"{rerank_recall(recon, true, ti):>9.2f}"
        print(row, flush=True)


if __name__ == "__main__":
    main()
