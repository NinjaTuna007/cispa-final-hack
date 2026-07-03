"""Generate (noisy recon, true bank index, model id) training pairs for the retrieval encoder.

Faces are sampled from the crop178 bank itself, so the clean positive is literally BANK[idx]
in exact deployment framing. Recons are noise-calibrated to the REAL gradient severity
(replica.make_synth calibrate=True) so the encoder trains on the real recon distribution.
Exact pairing via best_candidate_per_face. Stored uint8 to keep the pool small.
"""
import os, sys, time, argparse
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "recon"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reverse"))
from recon import replica
from reverse import harness as H
from lookup import discriminate as D

BANK = D.BANK
M = BANK.shape[0]


def gen(models, n_batches, seed0, out):
    Xs, IDs, MDs = [], [], []
    t0 = time.time()
    for b in range(n_batches):
        for i in models:
            g = torch.Generator().manual_seed(seed0 + b * 1000 + i)
            idx = torch.randperm(M, generator=g)[:128]
            faces = torch.from_numpy(np.ascontiguousarray(BANK[idx.numpy()])).float().div(255)
            labels = torch.randint(0, 200, (128,), generator=g)
            _, cand, conf = replica.make_synth(i, faces, labels, calibrate=True, seed=seed0 + b + i)
            cand = torch.nan_to_num(cand, 0., 0., 0.).clamp(0, 1)
            cidx = H.best_candidate_per_face(cand, faces)
            recon = cand[cidx].clamp(0, 1)
            Xs.append((recon * 255).round().to(torch.uint8))
            IDs.append(idx)
            MDs.append(torch.full((128,), i, dtype=torch.long))
        if (b + 1) % 10 == 0:
            n = (b + 1) * len(models) * 128
            print(f"  {n} pairs  ({time.time()-t0:.0f}s)", flush=True)
    X = torch.cat(Xs); ID = torch.cat(IDs); MD = torch.cat(MDs)
    torch.save({"X": X, "bank_idx": ID, "model": MD}, out)
    print("wrote", out, X.shape, f"({(time.time()-t0)/60:.1f}m)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="1,4,5,6,8,10,12,2")
    ap.add_argument("--nb", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "datasets", "retr_pool.pt"))
    a = ap.parse_args()
    gen([int(x) for x in a.models.split(",")], a.nb, a.seed, a.out)


if __name__ == "__main__":
    main()
