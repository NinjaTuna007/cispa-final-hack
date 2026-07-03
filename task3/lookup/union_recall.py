"""Does UNION(cosine shortlist, encoder shortlist) raise recall@1 over cosine alone?

Even if the learned encoder only TIES cosine, it may retrieve DIFFERENT true images, so the
union of both shortlists (SSIM-reranked) can have higher recall — directly = more exact swaps.
Replica ground truth per swappable model. Needs lookup/datasets/bank_retr_emb.npy (encoder bank).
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


def ssim_pick(recon_p, idxs):
    cand = torch.from_numpy(np.ascontiguousarray(BANK[np.asarray(sorted(set(idxs)))])).float().div_(255)
    order = sorted(set(idxs))
    s = lib.ssim_matrix(recon_p[None], cand)[0]
    return order[int(s.argmax())]


def main():
    models = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["1", "4", "6", "8", "5", "12", "10", "2"])]
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    enc = load_enc(os.path.join(HERE, "ckpt", "retr_enc.pt"), dev)
    be = torch.from_numpy(np.load(os.path.join(HERE, "datasets", "bank_retr_emb.npy")))
    K = int(os.environ.get("K", "256"))
    print(f"recall@1: cosine vs encoder vs UNION (K={K})")
    print(f"{'model':<8}{'cos':>7}{'enc':>7}{'union':>7}{'Δunion':>8}")
    for i in models:
        recon, true, _ = D.recon_for(i)
        cti = cos_topk(recon, 24, K)
        with torch.no_grad():
            qe = enc(recon.to(dev)).cpu()
        eti = (qe @ be.t()).topk(K, dim=1).indices
        cos = enc_ = uni = 0
        for p in range(128):
            t = true[p].item()
            cpick = ssim_pick(recon[p], cti[p].tolist())
            epick = ssim_pick(recon[p], eti[p].tolist())
            upick = ssim_pick(recon[p], cti[p].tolist() + eti[p].tolist())
            cos += int(cpick == t); enc_ += int(epick == t); uni += int(upick == t)
        print(f"model{i:<3}{cos/128:>7.2f}{enc_/128:>7.2f}{uni/128:>7.2f}{(uni-cos)/128:>+8.2f}", flush=True)


if __name__ == "__main__":
    main()
