"""Matcher precision experiment (replica ground truth).

The gain cap is match precision (right identity, wrong photo). Test whether:
  - a finer low-pass resolution k discriminates photos better, and
  - re-ranking the cosine shortlist by full-res grader-SSIM
raise recall@1 (NN == true source) for the crisp models.
"""
import os, sys
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "recon"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from recon import replica, lib
from lookup import discriminate as D
BANK = D.BANK


def lp(x, k):
    y = F.interpolate(x, size=(k, k), mode="area").reshape(x.shape[0], -1)
    y = y - y.mean(1, keepdim=True)
    return y / (y.std(1, keepdim=True) + 1e-6)


def topk_idx(recons, k, topk=32, chunk=16384):
    P = recons.shape[0]; rv = lp(recons, k); D_ = rv.shape[1]
    tv = torch.full((P, topk), -1e9); ti = torch.zeros((P, topk), dtype=torch.long)
    for s in range(0, BANK.shape[0], chunk):
        e = min(s + chunk, BANK.shape[0])
        bc = torch.from_numpy(np.ascontiguousarray(BANK[s:e])).float().div_(255)
        sim = rv @ lp(bc, k).t()
        cat = torch.cat([tv, sim], 1); cati = torch.cat([ti, torch.arange(s, e).expand(P, -1)], 1)
        v, ii = cat.topk(topk, 1); tv, ti = v, torch.gather(cati, 1, ii)
    return ti


def recon_for(i, seed=0):
    torch.manual_seed(seed)
    idx = torch.randperm(BANK.shape[0])[:128].sort().values
    faces = torch.from_numpy(np.ascontiguousarray(BANK[idx.numpy()])).float().div_(255)
    labels = torch.randint(0, 200, (128,))
    _, cand, conf = replica.make_synth(i, faces, labels, calibrate=True, seed=seed + 1)
    cand = torch.nan_to_num(cand, 0., 0., 0.)
    recon = cand[conf.argsort(descending=True)[:128]].clamp(0, 1)
    S = lib.ssim_matrix(recon, faces)
    from scipy.optimize import linear_sum_assignment
    r, c = linear_sum_assignment(-S.numpy())
    true = torch.zeros(128, dtype=torch.long); true[r] = idx[c]
    return recon, true


def main():
    models = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["1", "4", "6", "8"])]
    print("recall@1 (NN==true source) — cosine@k, and cosine-shortlist re-ranked by SSIM")
    print(f"{'model':<8}{'cos16':>8}{'cos24':>8}{'cos32':>8}{'cos40':>8}{'ssim@24':>9}{'ssim@32':>9}")
    for i in models:
        recon, true = recon_for(i)
        row = f"model{i:<3}"
        for k in [16, 24, 32, 40]:
            ti = topk_idx(recon, k)
            row += f"{(ti[:, 0] == true).float().mean():>8.2f}"
        # ssim re-rank on the cos@k shortlist
        for k in [24, 32]:
            ti = topk_idx(recon, k)
            hit = 0
            for p in range(128):
                cand = torch.from_numpy(np.ascontiguousarray(BANK[ti[p].numpy()])).float().div_(255)
                s = lib.ssim_matrix(recon[p:p+1], cand)[0]
                hit += int(ti[p][s.argmax()] == true[p])
            row += f"{hit/128:>9.2f}"
        print(row)


if __name__ == "__main__":
    main()
