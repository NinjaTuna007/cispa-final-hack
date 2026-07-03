"""Precompute FaceNet embeddings for the full crop178 CelebA bank.

Output: lookup/datasets/bank_emb.npy, (202599, 512) float32, L2-normalized, in the SAME
order as datasets/banks/crop178.npy (so bank index j maps identically in the matcher).
~8 min on MPS.
"""
import os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lookup.facenet_embed import Embedder

HERE = os.path.dirname(__file__)
BANK_PATH = os.path.join(HERE, "datasets/banks/crop178.npy")
OUT = os.path.join(HERE, "datasets/bank_emb.npy")


def main():
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    emb = Embedder(device=dev)
    bank = np.load(BANK_PATH, mmap_mode="r")
    M = bank.shape[0]
    out = np.empty((M, 512), dtype=np.float32)
    step = 4096
    t0 = time.time()
    for s in range(0, M, step):
        e = min(s + step, M)
        x = torch.from_numpy(np.ascontiguousarray(bank[s:e])).float().div(255)
        out[s:e] = emb.embed(x, batch=512).numpy()
        if (s // step) % 5 == 0:
            el = time.time() - t0
            print(f"{e}/{M}  {e/el:.0f} img/s  ETA {(M-e)/(e/el)/60:.1f}m", flush=True)
    np.save(OUT, out)
    print("wrote", OUT, out.shape, "in", f"{(time.time()-t0)/60:.1f}m")


if __name__ == "__main__":
    main()
