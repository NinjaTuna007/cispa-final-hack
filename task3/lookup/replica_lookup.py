"""DEFINITIVE ground-truth test of the lookup strategy (STRATEGY.md §7).

Draw 128 'private' faces that ARE members of the full CelebA bank (crop178), run the
REAL model fwd/bwd on them, run our analytic attack -> recon (noise-calibrated to the
real gradient), then run the lookup against the full 202k bank. Because we KNOW the
true faces, we can measure the ACTUAL swap score:

  current = Hungarian-SSIM(recon, true_faces)          # what we score today
  swap    = Hungarian-SSIM(looked-up images, faces)    # what we'd score after swap
  recall  = fraction of recons whose NN is the true source image

This is the ceiling of the strategy assuming private images are exact crop178 CelebA
members. It also gives the margin signature of genuine matches, to compare vs real.
"""
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "recon"))  # so replica's `import lib` works
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from recon import replica, lib
from lookup.control import match

HERE = os.path.dirname(__file__)
BANK = np.load(os.path.join(HERE, "datasets/banks/crop178.npy"), mmap_mode="r")


def run(i, n=128, seed=0):
    torch.manual_seed(seed)
    idx = torch.randperm(BANK.shape[0])[:n].sort().values           # true source indices
    faces = torch.from_numpy(np.ascontiguousarray(BANK[idx.numpy()])).float().div_(255)
    labels = torch.randint(0, 200, (n,))
    # real fwd/bwd + analytic attack, noise-calibrated to the real gradient
    _, cand, conf = replica.make_synth(i, faces, labels, calibrate=True, seed=seed + 1)
    cand = torch.nan_to_num(cand, 0., 0., 0.)
    order = conf.argsort(descending=True)[:n]
    recon = cand[order].clamp(0, 1)
    # lookup
    bs, mg, bi, topidx = match(recon, BANK)
    looked = torch.from_numpy(np.ascontiguousarray(BANK[bi.numpy()])).float().div_(255)
    # scores (Hungarian, grader-style)
    cur = replica.hungarian_ssim(recon, faces)[0]
    swp = replica.hungarian_ssim(looked, faces)[0]
    # recall: NN index is a TRUE source index (the private set)?
    true_set = set(idx.tolist())
    recall = np.mean([int(bi[p].item()) in true_set for p in range(n)])
    # exact recall: how many recons whose NN == correct paired source (via cand order)
    inr = ((cand >= 0) & (cand <= 1)).float().mean().item()
    return dict(model=i, inr=inr, current=float(cur), swap=float(swp), recall=float(recall),
                match_ssim_mean=float(bs.mean()), margin_mean=float(mg.mean()),
                margin_gt12=int((mg > 0.12).sum()))


def main():
    models = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["1", "4", "5", "6", "8", "10", "12"])]
    print("REPLICA ground-truth lookup test — private faces ARE crop178 CelebA members")
    print(f"{'model':<7}{'inr':>6}{'current':>9}{'swap':>8}{'Δ':>8}{'recall':>8}{'match_ssim':>12}{'margin':>8}{'>0.12':>7}")
    for i in models:
        r = run(i)
        print(f"model{r['model']:<2}{r['inr']:>6.2f}{r['current']:>9.3f}{r['swap']:>8.3f}"
              f"{r['swap']-r['current']:>+8.3f}{r['recall']:>8.2f}{r['match_ssim_mean']:>12.3f}"
              f"{r['margin_mean']:>8.3f}{r['margin_gt12']:>7}")


if __name__ == "__main__":
    main()
