"""Diagnose the zero emb-recall: is it a pipeline bug or a noise domain-gap?

(A) CLEAN sanity: embed the true bank crops themselves -> recall@1 vs bank_emb. Must be ~1.0
    (else the embed/bank pipeline is buggy: normalization/order mismatch).
(B) SIGNAL: for the noisy replica recon and for the REFINED recon (_ens), report the emb
    cosine to the TRUE bank image vs the mean cosine to random bank images, and the rank of
    the true image. If refined >> raw, the fix is to query with the refiner; if both ~0, the
    embedding can't survive our reconstruction noise (facenet dead, try ArcFace).
"""
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "recon"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lookup import discriminate as D, build_swap as B
from lookup.emb_match import EmbMatcher


def rank_of(qemb, bank_emb, true_idx):
    """rank (1=best) of true_idx in cosine order; also cos to true and mean cos."""
    sims = (qemb @ bank_emb.t())                       # (P,M)
    ranks, cos_true, cos_mean = [], [], []
    for p in range(qemb.shape[0]):
        ct = float(sims[p, true_idx[p]])
        r = int((sims[p] > ct).sum().item()) + 1
        ranks.append(r); cos_true.append(ct); cos_mean.append(float(sims[p].mean()))
    return np.array(ranks), np.array(cos_true), np.array(cos_mean)


def main():
    models = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["1", "4", "12"])]
    E = EmbMatcher(device="mps")
    be = E.bank_emb
    print("(A) CLEAN sanity (embed true crops) + (B) noisy replica recon signal")
    print(f"{'model':<7}{'clean_r@1':>10}{'raw_med_rank':>14}{'raw_cosT':>10}{'raw_cosR':>10}{'raw_r@128':>10}")
    for i in models:
        recon, true, faces = D.recon_for(i)
        # (A) clean crops embedded
        cq = E.emb.embed(faces)
        cr, _, _ = rank_of(cq, be, true)
        clean_r1 = float((cr == 1).mean())
        # (B) raw noisy recon
        rq = E.emb.embed(recon)
        rr, ctrue, cmean = rank_of(rq, be, true)
        raw_r128 = float((rr <= 128).mean())
        print(f"model{i:<2}{clean_r1:>10.2f}{np.median(rr):>14.0f}{ctrue.mean():>10.3f}{cmean.mean():>10.3f}{raw_r128:>10.2f}")


if __name__ == "__main__":
    main()
