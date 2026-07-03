"""Prototype: contrastive shortlist encoder for the lookup swap (Lever 1).

Goal: beat the raw-pixel cosine shortlist (sl@128 = 0.55/0.32/... measured in
precision_probe.py) by learning an embedding f such that f(noisy_recon) retrieves
the exact clean CelebA source. Trained ENTIRELY on the replica (unlimited free
(recon, source) pairs), used as the shortlist; the existing SSIM rerank still picks
the exact photo. Offline, read-only, NO oracle.

Reports:
  A) held-out replica shortlist recall  : learned vs pixel-cosine (the ceiling lift)
  B) real-recon transfer signature      : do REAL recons find genuine exact matches
     (high SSIM at the retrieved NN, framing-style) under the learned embedding?

Run: .venv/bin/python vit_attack/contrastive.py <model> [epochs]
"""
import os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "recon"))
sys.path.insert(0, os.path.join(HERE, ".."))
import lib
from recon import replica
from lookup import discriminate as D

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
BANK = D.BANK
M = BANK.shape[0]
SCRATCH = "/private/tmp/claude-501/-Users-michael-Documents-GitHub-cispa-worktrees-cispa-1-task3/862781bf-3e45-4d82-99e0-03b61a8c639f/scratchpad"


# ---------------------------------------------------------------- pair generation
def gen_pairs(i, n_batches, seed0, calibrate=False):
    """Return (recons, sources, src_idx): replica recons paired to their exact clean
    bank source. Faces sampled from the full 202k bank. calibrate=False skips the
    expensive noise-matching (augment() supplies training noise); use calibrate=True
    for the small held-out VAL set so recall is measured at realistic noise."""
    R, C, IDX = [], [], []
    for b in range(n_batches):
        seed = seed0 + b
        torch.manual_seed(seed)
        idx = torch.randperm(M)[:128].sort().values
        faces = torch.from_numpy(np.ascontiguousarray(BANK[idx.numpy()])).float().div(255)
        labels = torch.randint(0, 200, (128,))
        _, cand, conf = replica.make_synth(i, faces, labels, calibrate=calibrate, seed=seed + 1)
        cand = torch.nan_to_num(cand, 0., 0., 0.)
        order = conf.argsort(descending=True)[:128]
        recon = cand[order].clamp(0, 1)
        S = lib.ssim_matrix(recon, faces)
        from scipy.optimize import linear_sum_assignment
        r, c = linear_sum_assignment(-S.numpy())
        R.append(recon[r]); C.append(faces[c]); IDX.append(idx[c])
    return torch.cat(R), torch.cat(C), torch.cat(IDX)


# ---------------------------------------------------------------- encoder
class Enc(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        def blk(ci, co): return nn.Sequential(nn.Conv2d(ci, co, 3, 2, 1),
                                              nn.BatchNorm2d(co), nn.GELU())
        self.net = nn.Sequential(blk(3, 48), blk(48, 96), blk(96, 192), blk(192, 256),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.proj = nn.Linear(256, d)

    def forward(self, x):
        return F.normalize(self.proj(self.net(x)), dim=1)


def augment(x, g):
    """Bracket the real (non-Gaussian, 'less white') recon noise: mix of additive
    heavy-tailed noise + light blur + gamma jitter. Key transfer insurance."""
    n = x.shape[0]
    s = (0.05 + 0.30 * torch.rand(n, 1, 1, 1, device=x.device, generator=None))
    x = x + s * torch.randn_like(x)
    if torch.rand(1).item() < 0.5:                       # occasional smoothing
        k = torch.ones(3, 1, 3, 3, device=x.device) / 9
        x = F.conv2d(x, k, padding=1, groups=3)
    gamma = (0.7 + 0.6 * torch.rand(n, 1, 1, 1, device=x.device))
    x = x.clamp(1e-3, 1) ** gamma
    return x.clamp(0, 1)


# ---------------------------------------------------------------- train
def info_nce(R, C, temp=0.07):
    logits = (R @ C.t()) / temp
    tgt = torch.arange(R.shape[0], device=R.device)
    return 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.t(), tgt))


def train(i, epochs=12, bs=256):
    print(f"[model{i}] generating pairs...", flush=True); t0 = time.time()
    tr_r, tr_c, _ = gen_pairs(i, 80, seed0=0, calibrate=False)     # ~10k train pairs (fast)
    va_r, va_c, va_idx = gen_pairs(i, 8, seed0=9000, calibrate=True)  # held-out @ real noise
    print(f"  train={tr_r.shape[0]} val={va_r.shape[0]} ({time.time()-t0:.0f}s)", flush=True)
    enc = Enc().to(DEV)
    opt = torch.optim.AdamW(enc.parameters(), lr=2e-3, weight_decay=1e-4)
    N = tr_r.shape[0]
    g = torch.Generator().manual_seed(0)
    for ep in range(epochs):
        enc.train(); perm = torch.randperm(N, generator=g)
        tot = 0.0
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            rc = augment(tr_r[idx].to(DEV), g)           # noisy recon + aug
            cl = tr_c[idx].to(DEV)                        # clean source
            loss = info_nce(enc(rc), enc(cl))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        print(f"  ep{ep+1:2d} loss={tot/N:.4f}", flush=True)
    return enc, (va_r, va_c, va_idx)


# ---------------------------------------------------------------- eval
@torch.no_grad()
def encode_bank(enc, chunk=8192):
    embs = torch.empty(M, 128)
    for s in range(0, M, chunk):
        e = min(s + chunk, M)
        bc = torch.from_numpy(np.ascontiguousarray(BANK[s:e])).float().div_(255).to(DEV)
        embs[s:e] = enc(bc).cpu()
    return embs


def pixel_vecs(imgs, k=24):
    y = F.interpolate(imgs, size=(k, k), mode="area").reshape(imgs.shape[0], -1)
    y = y - y.mean(1, keepdim=True)
    return y / (y.std(1, keepdim=True) + 1e-6)


@torch.no_grad()
def sl_recall(qvecs, bank_embs, true_idx, ks=(1, 32, 128, 512)):
    sims = qvecs @ bank_embs.t()                          # (Q, M)
    order = sims.argsort(1, descending=True)
    ranks = torch.tensor([ (order[p] == true_idx[p]).nonzero()[0,0].item()
                           if (order[p]==true_idx[p]).any() else M
                           for p in range(qvecs.shape[0]) ])
    return {k: float((ranks < k).float().mean()) for k in ks}


@torch.no_grad()
def real_transfer(i, enc, bank_embs, topk=64):
    """On the REAL recon: retrieve top-k by learned emb, SSIM-rerank, report the
    SSIM of the chosen NN (proxy for 'genuine exact match'), vs the pixel matcher."""
    rr = D.real_recon(i)                                  # (128,3,64,64) real analytic
    qe = enc(rr.to(DEV)).cpu()
    sims = qe @ bank_embs.t()
    top = sims.topk(topk, 1).indices
    best_ssim = torch.empty(128)
    for p in range(128):
        cimg = torch.from_numpy(np.ascontiguousarray(BANK[top[p].numpy()])).float().div_(255)
        best_ssim[p] = lib.ssim_matrix(rr[p:p+1], cimg)[0].max()
    return best_ssim


if __name__ == "__main__":
    i = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    enc, (va_r, va_c, va_idx) = train(i, epochs)
    print(f"[model{i}] encoding bank...", flush=True); t0 = time.time()
    enc.eval()
    bank_embs = encode_bank(enc)
    print(f"  bank encoded ({time.time()-t0:.0f}s)", flush=True)
    qe = enc(va_r.to(DEV)).cpu()
    learned = sl_recall(qe, bank_embs, va_idx)
    # pixel baseline on the SAME held-out queries
    bank_px = torch.empty(M, 3*24*24)
    for s in range(0, M, 16384):
        e = min(s+16384, M)
        bc = torch.from_numpy(np.ascontiguousarray(BANK[s:e])).float().div_(255)
        bank_px[s:e] = pixel_vecs(bc)
    pixel = sl_recall(pixel_vecs(va_r), bank_px, va_idx)
    print(f"\n[model{i}] HELD-OUT SHORTLIST RECALL (learned vs pixel):")
    for k in (1,32,128,512):
        print(f"   @{k:<4} learned={learned[k]:.3f}   pixel={pixel[k]:.3f}   Δ={learned[k]-pixel[k]:+.3f}")
    ss = real_transfer(i, enc, bank_embs)
    q = lambda p: float(np.percentile(ss.numpy(), p))
    print(f"[model{i}] REAL-recon NN SSIM (learned shortlist): "
          f"med={q(50):.3f} p75={q(75):.3f} p90={q(90):.3f}  >0.6:{int((ss>0.6).sum())}/128")
    torch.save(enc.state_dict(), os.path.join(SCRATCH, f"enc_model{i}.pt"))
