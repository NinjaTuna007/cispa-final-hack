"""Recall of the LEARNED retrieval encoder vs the cosine shortlist, on replica ground truth.

For each model: replica recon + true bank idx. Learned encoder embeds the recon, retrieves
top-K from bank_retr_emb, then SSIM re-ranks. Reports:
  cos_r@1     : cosine@24/512 -> SSIM re-rank -> NN==true       (current-best cheap matcher)
  retr_r@K    : true idx in encoder top-K shortlist             (learned recall ceiling)
  retr_r@1    : encoder shortlist -> SSIM re-rank -> NN==true    (deployed learned pipeline)
"""
import os, sys
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "recon"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from recon import lib
from lookup import discriminate as D
from lookup.embed_bank_retr import load_enc

HERE = os.path.dirname(__file__)
BANK = D.BANK
M = BANK.shape[0]


def lp(x, k):
    y = F.interpolate(x, size=(k, k), mode="area").reshape(x.shape[0], -1)
    y = y - y.mean(1, keepdim=True)
    return y / (y.std(1, keepdim=True) + 1e-6)


def cos_topk(recons, k, topk, chunk=16384):
    P = recons.shape[0]; rv = lp(recons, k)
    tv = torch.full((P, topk), -1e9); ti = torch.zeros((P, topk), dtype=torch.long)
    for s in range(0, M, chunk):
        e = min(s + chunk, M)
        bc = torch.from_numpy(np.ascontiguousarray(BANK[s:e])).float().div_(255)
        sim = rv @ lp(bc, k).t()
        cat = torch.cat([tv, sim], 1); cati = torch.cat([ti, torch.arange(s, e).expand(P, -1)], 1)
        v, ii = cat.topk(topk, 1); tv, ti = v, torch.gather(cati, 1, ii)
    return ti


def ssim_rerank(recons, ti):
    nn = torch.zeros(recons.shape[0], dtype=torch.long)
    for p in range(recons.shape[0]):
        cand = torch.from_numpy(np.ascontiguousarray(BANK[ti[p].numpy()])).float().div_(255)
        s = lib.ssim_matrix(recons[p:p + 1], cand)[0]
        nn[p] = ti[p][s.argmax()]
    return nn


def main():
    models = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["1", "4", "6", "8", "5", "12", "10", "2"])]
    topk = int(os.environ.get("TOPK", "512"))
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    enc = load_enc(os.path.join(HERE, "ckpt", "retr_enc.pt"), dev)
    be = torch.from_numpy(np.load(os.path.join(HERE, "datasets", "bank_retr_emb.npy")))  # (M,d)
    print(f"recall — cosine@24/512 vs LEARNED encoder (topk={topk})")
    print(f"{'model':<8}{'cos_r@1':>9}{f'retr_r@{topk}':>12}{'retr_r@1':>10}{'Δr@1':>8}")
    for i in models:
        recon, true, _ = D.recon_for(i)
        cos_nn = ssim_rerank(recon, cos_topk(recon, 24, 512))
        cos_r1 = (cos_nn == true).float().mean().item()
        with torch.no_grad():
            qe = enc(recon.to(dev)).cpu()
        sims = qe @ be.t()
        ti = sims.topk(topk, dim=1).indices
        retr_rk = np.mean([int(true[p].item() in set(ti[p].tolist())) for p in range(128)])
        retr_nn = ssim_rerank(recon, ti)
        retr_r1 = (retr_nn == true).float().mean().item()
        print(f"model{i:<3}{cos_r1:>9.2f}{retr_rk:>12.2f}{retr_r1:>10.2f}{retr_r1-cos_r1:>+8.2f}", flush=True)


if __name__ == "__main__":
    main()
