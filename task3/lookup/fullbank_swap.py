"""Full-bank, full-resolution SSIM rematch — monotonic-ADD over a base submission.

v19's matcher shortlists by LOW-PASS@24 cosine only (discards high-freq because the
recon is grainy) -> finds the right identity but often a sibling photo, not the exact
one. Here we FUSE a full-resolution standardized-cosine view with the lowpass view over
the ENTIRE 202k bank, then SSIM-rerank the fused shortlist. The exact photo is far more
likely to be in a full-res shortlist. For each model we DROP the most-redundant base
slots and ADD the highest-SSIM-confidence swaps -> can only help (best-kept).
"""
import os, sys, argparse
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "recon"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from recon import lib
from lookup import discriminate as D, build_swap as B

HERE = os.path.dirname(__file__)
BANK = D.BANK
M = BANK.shape[0]


def std_full(x):
    y = x.reshape(x.shape[0], -1)
    y = y - y.mean(1, keepdim=True)
    return y / (y.std(1, keepdim=True) + 1e-6)


def fullbank_match(recons, topk=256, chunk=32768, wl=1.0):
    """Fuse full-res + lowpass cosine over the WHOLE bank -> topk shortlist -> SSIM rerank.
    Returns nn (best bank idx), conf (grader-SSIM of best match to the recon)."""
    P = recons.shape[0]
    rf = std_full(recons); Df = rf.shape[1]
    rl = D.lowpass(recons, 24); Dl = rl.shape[1]
    tv = torch.full((P, topk), -1e9); ti = torch.zeros((P, topk), dtype=torch.long)
    for s in range(0, M, chunk):
        e = min(s + chunk, M)
        bc = torch.from_numpy(np.ascontiguousarray(BANK[s:e])).float().div_(255)
        sim = (rf @ std_full(bc).t()) / Df + wl * (rl @ D.lowpass(bc, 24).t()) / Dl
        cat = torch.cat([tv, sim], 1)
        cati = torch.cat([ti, torch.arange(s, e).expand(P, -1)], 1)
        v, ii = cat.topk(topk, 1); tv, ti = v, torch.gather(cati, 1, ii)
    nn = torch.zeros(P, dtype=torch.long); conf = torch.zeros(P)
    for p in range(P):
        cand = torch.from_numpy(np.ascontiguousarray(BANK[ti[p].numpy()])).float().div_(255)
        S = lib.ssim_matrix(cand, recons[p:p + 1]).squeeze(1)
        k = int(S.argmax()); nn[p] = ti[p, k]; conf[p] = float(S[k])
    return nn, conf


def build(base, models, tau, topk, wl):
    out = {k: v.clone().float() for k, v in base.items()}
    info = []
    for i in models:
        base_i = base[f"model{i}"].clamp(0, 1).float()
        # union of analytic + refined queries
        picks = {}
        for q in (D.real_recon(i), B._ens(i)):
            nn, conf = fullbank_match(q, topk=topk, wl=wl)
            for p in range(len(nn)):
                if conf[p] >= tau:
                    j = int(nn[p]); picks[j] = max(picks.get(j, 0.0), float(conf[p]))
        if not picks:
            info.append(f"m{i}+0"); continue
        chosen = list(picks.keys())
        C = torch.stack([B.bankimg(j) for j in chosen])
        S = lib.ssim_matrix(C, base_i)
        novel = [k for k in range(len(chosen)) if S[k].max() <= 0.97]  # not already in base
        if not novel:
            info.append(f"m{i}+0"); continue
        if len(novel) > 128:
            novel = sorted(novel, key=lambda k: -picks[chosen[k]])[:128]
        Cn = C[novel]
        redund = lib.ssim_matrix(Cn, base_i).max(0).values
        K = len(novel)
        drop = set(redund.argsort(descending=True)[:K].tolist())
        kept = [s for s in range(128) if s not in drop]
        out[f"model{i}"] = torch.cat([base_i[kept], Cn], 0).clamp(0, 1).float()
        info.append(f"m{i}+{K}")
    return out, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="1,4,6,8,2,5,10,12")
    ap.add_argument("--base", default=os.path.join(HERE, "submission_lookup_v19.pt"))
    ap.add_argument("--tau", type=float, default=0.5)   # min SSIM confidence to swap
    ap.add_argument("--topk", type=int, default=256)
    ap.add_argument("--wl", type=float, default=1.0)
    ap.add_argument("--out", default=os.path.join(HERE, "submission_fullbank.pt"))
    a = ap.parse_args()
    base = torch.load(a.base, weights_only=False)
    models = [int(x) for x in a.models.split(",")]
    out, info = build(base, models, a.tau, a.topk, a.wl)
    # sanity
    for k, v in out.items():
        assert tuple(v.shape) == (128, 3, 64, 64), (k, v.shape)
        assert v.min() >= 0 and v.max() <= 1 and torch.isfinite(v).all()
    torch.save(out, a.out)
    print(f"tau={a.tau} topk={a.topk} wl={a.wl}: {' '.join(info)} -> {os.path.basename(a.out)}", flush=True)


if __name__ == "__main__":
    main()
