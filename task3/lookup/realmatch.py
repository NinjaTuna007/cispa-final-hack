"""Run the validated low-pass matcher (control.match) on REAL reconstructions and
compare the confidence signature against the positive control. Emit montages
(recon | best CelebA match) to eyeball exactness.

Usage: realmatch.py [models=1,4,6,12] [source=analytic|ens]
"""
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from recon import lib
from lookup.control import match
from lookup import feas

HERE = os.path.dirname(__file__)
BANKS = os.path.join(HERE, "datasets/banks")


def main():
    models = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else "1,4,6,12".split(","))]
    source = sys.argv[2] if len(sys.argv) > 2 else "analytic"
    bank = np.load(os.path.join(BANKS, "crop178.npy"), mmap_mode="r")
    print(f"REAL reconstructions vs full CelebA (crop178), source={source}, low-pass matcher")
    print(f"{'model':<8}{'mean_ssim':>11}{'max_ssim':>10}{'>0.7':>7}{'mean_margin':>13}{'>0.12':>7}{'>0.2':>7}")
    for mi in models:
        recons = feas.load_recons(mi, source)
        bs, mg, bi, _ = match(recons, bank)
        print(f"model{mi:<3}{bs.mean():>11.3f}{bs.max():>10.3f}{(bs>0.7).sum().item():>7}"
              f"{mg.mean():>13.3f}{(mg>0.12).sum().item():>7}{(mg>0.2).sum().item():>7}")
        feas.montage(recons, bank, bi, bs, os.path.join(HERE, f"real_m{mi}_{source}.png"), n=24)


if __name__ == "__main__":
    main()
