"""Positive-control matcher validation (STRATEGY.md §7).

Question: if a private image really IS in the CelebA bank, can our matcher find it
back after realistic reconstruction degradation (grain + smoothing)? If YES with a
large margin, then a NEGATIVE result on real reconstructions is trustworthy evidence
the private set is NOT in the bank. If the control itself fails, the matcher is too
weak and negatives are meaningless.

Matcher: low-pass (downsample to KxK) standardized-cosine prefilter -> full-res
grader-SSIM refine on the shortlist. Low-pass makes it robust to high-freq grain.
"""
import os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from recon import lib

HERE = os.path.dirname(__file__)
BANKS = os.path.join(HERE, "datasets/banks")


def lowpass(x, k):  # x (N,3,64,64) -> (N,3*k*k) standardized
    y = F.interpolate(x, size=(k, k), mode="area").reshape(x.shape[0], -1)
    y = y - y.mean(1, keepdim=True)
    return y / (y.std(1, keepdim=True) + 1e-6)


def match(recons, bank_u8, k=24, topk=32, chunk=16384):
    P = recons.shape[0]
    rv = lowpass(recons, k); D = rv.shape[1]
    top_val = torch.full((P, topk), -1e9); top_idx = torch.zeros((P, topk), dtype=torch.long)
    M = bank_u8.shape[0]
    for s in range(0, M, chunk):
        e = min(s + chunk, M)
        bc = torch.from_numpy(np.ascontiguousarray(bank_u8[s:e])).float().div_(255)
        bv = lowpass(bc, k)
        sim = rv @ bv.t()
        cat = torch.cat([top_val, sim], 1)
        cati = torch.cat([top_idx, torch.arange(s, e).expand(P, -1)], 1)
        v, ii = cat.topk(topk, dim=1); top_val, top_idx = v, torch.gather(cati, 1, ii)
    best_ssim = torch.zeros(P); margin = torch.zeros(P); best_idx = torch.zeros(P, dtype=torch.long)
    rank_of_true = None
    for p in range(P):
        idx = top_idx[p]
        cand = torch.from_numpy(np.ascontiguousarray(bank_u8[idx.numpy()])).float().div_(255)
        s = lib.ssim_matrix(recons[p:p+1], cand)[0]
        sv, si = s.sort(descending=True)
        best_ssim[p] = sv[0]; margin[p] = sv[0]-sv[1]; best_idx[p] = idx[si[0]]
    return best_ssim, margin, best_idx, top_idx


def degrade(clean, kind, sigma):
    if kind == "noise":
        g = torch.zeros(1).normal_(0, 1)  # placeholder to avoid unused
    torch.manual_seed(0)
    if kind == "noise":
        return (clean + torch.randn_like(clean) * sigma).clamp(0, 1)
    if kind == "blur":
        k = 2 * int(sigma) + 1
        return F.avg_pool2d(F.pad(clean, (k//2,)*4, mode="reflect"), k, 1)
    if kind == "noise+blur":
        n = (clean + torch.randn_like(clean) * sigma).clamp(0, 1)
        return F.avg_pool2d(F.pad(n, (3,)*4, mode="reflect"), 7, 1)
    return clean


def main():
    bank = np.load(os.path.join(BANKS, "crop178.npy"), mmap_mode="r")
    torch.manual_seed(1)
    sel = torch.randperm(bank.shape[0])[:128].sort().values
    clean = torch.from_numpy(np.ascontiguousarray(bank[sel.numpy()])).float().div_(255)
    print("POSITIVE CONTROL: 128 known bank images, degraded, matched vs full 202k bank")
    print(f"{'degradation':<16}{'recall@1':>10}{'in_top32':>10}{'mean_ssim':>11}{'mean_margin':>12}")
    for kind, sigma in [("noise",0.10),("noise",0.20),("noise",0.35),("blur",1),("noise+blur",0.25)]:
        deg = degrade(clean, kind, sigma)
        bs, mg, bi, topidx = match(deg, bank)
        r1 = (bi == sel).float().mean().item()
        intop = torch.tensor([sel[p].item() in topidx[p].tolist() for p in range(128)]).float().mean().item()
        print(f"{kind+'/'+str(sigma):<16}{r1:>10.2f}{intop:>10.2f}{bs.mean():>11.3f}{mg.mean():>12.3f}")


if __name__ == "__main__":
    main()
