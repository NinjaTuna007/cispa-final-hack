"""Fast encoder-only recall on the full 202k bank (no slow cosine passes).

Uses a precomputed bank embedding (bank_retr_emb.npy). Per model: replica recon + true idx,
embed recon with the encoder, retrieve top-K over 202k, SSIM re-rank. Prints encoder recall
vs the KNOWN cosine baseline (measured earlier via rerank_topk / emb_recall).
"""
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "recon"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from recon import lib
from lookup import discriminate as D
from lookup.embed_bank_retr import load_enc

HERE = os.path.dirname(__file__)
BANK = D.BANK
# cosine recall@1 baseline (rerank_topk best over topk; emb_recall) — for side-by-side reference
COS_R1 = {1: 0.47, 4: 0.56, 6: 0.27, 8: 0.20, 5: 0.26, 12: 0.36, 10: 0.17, 2: 0.46}


def ssim_rerank(recon, ti):
    nn = torch.zeros(recon.shape[0], dtype=torch.long)
    for p in range(recon.shape[0]):
        cand = torch.from_numpy(np.ascontiguousarray(BANK[ti[p].numpy()])).float().div_(255)
        s = lib.ssim_matrix(recon[p:p + 1], cand)[0]
        nn[p] = ti[p][s.argmax()]
    return nn


def main():
    models = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["1", "4", "6", "8", "5", "12", "10", "2"])]
    ckpt = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "ckpt", "retr_enc.pt")
    topk = int(os.environ.get("TOPK", "512"))
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    enc = load_enc(ckpt, dev)
    be = torch.from_numpy(np.load(os.path.join(HERE, "datasets", "bank_retr_emb.npy")))
    print(f"encoder={os.path.basename(ckpt)}  topk={topk}")
    print(f"{'model':<8}{'cos_r@1':>9}{f'retr_r@{topk}':>12}{'retr_r@1':>10}{'Δvs_cos':>9}")
    tot_c = tot_r = 0.0
    for i in models:
        recon, true, _ = D.recon_for(i)
        with torch.no_grad():
            qe = enc(recon.to(dev)).cpu()
        sims = qe @ be.t()
        ti = sims.topk(topk, dim=1).indices
        rk = np.mean([int(true[p].item() in set(ti[p].tolist())) for p in range(128)])
        nn = ssim_rerank(recon, ti)
        r1 = (nn == true).float().mean().item()
        c = COS_R1.get(i, float("nan"))
        tot_c += c; tot_r += r1
        print(f"model{i:<3}{c:>9.2f}{rk:>12.2f}{r1:>10.2f}{r1-c:>+9.2f}", flush=True)
    print(f"{'MEAN':<8}{tot_c/len(models):>9.2f}{'':>12}{tot_r/len(models):>10.2f}{(tot_r-tot_c)/len(models):>+9.2f}")


if __name__ == "__main__":
    main()
