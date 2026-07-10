"""Embed the full crop178 bank with the trained retrieval encoder.
Output: lookup/datasets/bank_retr_emb.npy (202599, emb) float32, same order as crop178.npy.
"""
import os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lookup.retr_model import Encoder

HERE = os.path.dirname(__file__)
BANK_PATH = os.path.join(HERE, "datasets/banks/crop178.npy")


def load_enc(ckpt, dev):
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    enc = Encoder(emb=ck["emb"], width=ck["width"]).to(dev).eval()
    enc.load_state_dict(ck["state"])
    return enc


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(HERE, "ckpt", "retr_enc.pt"))
    ap.add_argument("--out", default=os.path.join(HERE, "datasets", "bank_retr_emb.npy"))
    a = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    enc = load_enc(a.ckpt, dev)
    bank = np.load(BANK_PATH, mmap_mode="r")
    M = bank.shape[0]
    emb_d = enc.head[-1].out_features
    out = np.empty((M, emb_d), dtype=np.float32)
    t0 = time.time()
    step = 512
    with torch.no_grad():
        for s in range(0, M, step):
            e = min(s + step, M)
            x = torch.from_numpy(np.ascontiguousarray(bank[s:e])).float().div_(255).to(dev)
            out[s:e] = enc(x).cpu().numpy()
            if (s // step) % 5 == 0:
                print(f"{e}/{M} ({time.time()-t0:.0f}s)", flush=True)
    np.save(a.out, out)
    print("wrote", a.out, out.shape, f"{(time.time()-t0)/60:.1f}m")


if __name__ == "__main__":
    main()
