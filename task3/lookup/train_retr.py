"""Train the learned recon<->bank retrieval encoder (InfoNCE).

Pool = (noisy recon, true bank idx, model) from retr_data.py. Each step:
  anchor  = enc(recon)                      (noisy query, as at deployment)
  pos     = enc(BANK[bank_idx])             (the true clean bank image)
  negs    = enc(BANK[random idx])           (R extra random bank distractors) + in-batch
  loss    = InfoNCE(anchor, [pos ; negs])   (positive is the matching clean image)
At deployment the bank is embedded with enc(clean); a recon query retrieves its nearest.

Periodic eval: retrieval recall@1 over a fixed 30k-bank subset (proxy for full-bank recall).
Saves lookup/ckpt/retr_enc.pt.
"""
import os, sys, time, argparse
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lookup.retr_model import Encoder
from lookup import discriminate as D

HERE = os.path.dirname(__file__)
# Load the full crop178 bank into RAM (2.5GB) — random per-step reads from the mmap thrash
# the disk (768 random rows/step) and stall training in I/O wait.
print("loading bank into RAM...", flush=True)
BANK = torch.from_numpy(np.load(os.path.join(HERE, "datasets/banks/crop178.npy")))   # (M,3,64,64) uint8 in RAM
M = BANK.shape[0]


def bank_imgs(idx, dev):
    return BANK[torch.as_tensor(np.asarray(idx), dtype=torch.long)].float().div(255).to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=os.path.join(HERE, "datasets", "retr_pool.pt"))
    ap.add_argument("--out", default=os.path.join(HERE, "ckpt", "retr_enc.pt"))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--negs", type=int, default=512)
    ap.add_argument("--emb", type=int, default=128)
    ap.add_argument("--width", type=int, default=48)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--temp", type=float, default=0.05)
    a = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    d = torch.load(a.pool, weights_only=False)
    X, BID, MOD = d["X"], d["bank_idx"], d["model"]        # uint8 recon, bank idx, model id
    N = X.shape[0]
    print(f"pool {N} pairs, models {sorted(set(MOD.tolist()))}, dev={dev}")

    # fixed eval set: 2000 held-out pairs + a 30k random bank gallery (includes the 2000 true)
    g = torch.Generator().manual_seed(123)
    perm = torch.randperm(N, generator=g)
    ev = perm[:2000]; tr = perm[2000:]
    ev_true = BID[ev]
    gal_extra = torch.randperm(M, generator=g)[:30000]
    gal_idx = torch.unique(torch.cat([ev_true, gal_extra]))          # ensure positives present

    enc = Encoder(emb=a.emb, width=a.width).to(dev)
    opt = torch.optim.AdamW(enc.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)

    @torch.no_grad()
    def evaluate():
        enc.eval()
        # embed gallery
        ge = []
        for s in range(0, gal_idx.shape[0], 2048):
            ge.append(enc(bank_imgs(gal_idx[s:s + 2048], dev)).cpu())
        ge = torch.cat(ge)                                          # (G,d)
        pos_in_gal = {int(j): k for k, j in enumerate(gal_idx.tolist())}
        hit = 0
        for s in range(0, ev.shape[0], 512):
            xb = X[ev[s:s + 512]].float().div(255).to(dev)
            qe = enc(xb).cpu()
            sims = qe @ ge.t()
            nn = sims.argmax(1)
            for r, e in enumerate(range(s, min(s + 512, ev.shape[0]))):
                hit += int(gal_idx[nn[r]].item() == ev_true[e].item())
        enc.train()
        return hit / ev.shape[0]

    t0 = time.time()
    for ep in range(a.epochs):
        order = tr[torch.randperm(tr.shape[0])]
        tot = 0.0
        for s in range(0, order.shape[0] - a.bs, a.bs):
            b = order[s:s + a.bs]
            recon = X[b].float().div(255).to(dev)
            pos = bank_imgs(BID[b], dev)
            neg = bank_imgs(torch.randperm(M)[:a.negs], dev)
            za = enc(recon); zp = enc(pos); zn = enc(neg)
            gallery = torch.cat([zp, zn], 0)                        # (bs+negs, d)
            logits = (za @ gallery.t()) / a.temp
            loss = F.cross_entropy(logits, torch.arange(za.shape[0], device=dev))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        sched.step()
        if (ep + 1) % 4 == 0 or ep == 0:
            r1 = evaluate()
            print(f"ep{ep+1:03d} loss={tot/(order.shape[0]//a.bs):.3f} recall@1(30k)={r1:.3f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    torch.save({"state": enc.state_dict(), "emb": a.emb, "width": a.width}, a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
