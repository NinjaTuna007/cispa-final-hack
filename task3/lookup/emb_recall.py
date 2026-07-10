"""Does the FaceNet embedding shortlist raise matcher RECALL vs low-pass cosine?

Replica ground truth: draw 128 faces that ARE crop178 bank members, run real fwd/bwd +
analytic attack -> noisy recon, and check whether the matcher recovers the TRUE bank index.

Compares, per model:
  cos_r@1   : current low-pass-cosine@32 shortlist -> SSIM re-rank -> NN==true     (build_swap.match_rerank)
  emb_top1  : FaceNet emb NN (no SSIM re-rank) == true
  emb_r@K   : true index is IN the emb top-K shortlist  (recall ceiling of the emb shortlist)
  emb_r@1   : emb shortlist -> SSIM re-rank -> NN==true                            (the deployed pipeline)
"""
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "recon"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lookup import discriminate as D, build_swap as B
from lookup.emb_match import EmbMatcher


def main():
    models = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["1", "4", "5", "6", "8", "10", "12", "2"])]
    topk = int(os.environ.get("TOPK", "128"))
    E = EmbMatcher(device="mps")
    print(f"Replica recall@1 — cosine vs FaceNet-embedding shortlist (topk={topk})")
    print(f"{'model':<8}{'cos_r@1':>9}{'emb_top1':>10}{f'emb_r@{topk}':>10}{'emb_r@1':>9}{'Δr@1':>8}")
    for i in models:
        recon, true, faces = D.recon_for(i)
        # current cosine pipeline
        nn_c, _ = B.match_rerank(recon)
        cos_r1 = (nn_c == true).float().mean().item()
        # embedding pipeline
        ti, emb_mg, _ = E.shortlist(recon, topk=topk)
        emb_top1 = (ti[:, 0] == true).float().mean().item()
        emb_rk = np.mean([int(true[p].item() in set(ti[p].tolist())) for p in range(128)])
        nn_e, _, _, _ = E.match(recon, topk=topk)
        emb_r1 = (nn_e == true).float().mean().item()
        print(f"model{i:<3}{cos_r1:>9.2f}{emb_top1:>10.2f}{emb_rk:>10.2f}{emb_r1:>9.2f}{emb_r1-cos_r1:>+8.2f}")


if __name__ == "__main__":
    main()
