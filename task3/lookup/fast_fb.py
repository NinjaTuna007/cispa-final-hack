"""Fast full-bank matcher: fuse full-res(64) + lowpass(24) standardized cosine over the
WHOLE bank -> top-1 nn + margin (no slow SSIM rerank). Monotonic-ADD over v19 base.
Preloads the whole standardized bank into RAM once (avoids per-image mmap random reads).
"""
import os, sys, argparse, time
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "recon"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from recon import lib
from lookup import discriminate as D, build_swap as B

HERE = os.path.dirname(__file__)
BANK = D.BANK  # (M,3,64,64) uint8 mmap
M = BANK.shape[0]


def std_full(x):
    y = x.reshape(x.shape[0], -1)
    y = y - y.mean(1, keepdim=True)
    return y / (y.std(1, keepdim=True) + 1e-6)


def match(recons, wl=1.0, chunk=40000):
    P = recons.shape[0]
    rf = std_full(recons); Df = rf.shape[1]
    rl = D.lowpass(recons, 24); Dl = rl.shape[1]
    best1 = torch.full((P,), -1e9); best2 = torch.full((P,), -1e9); nn = torch.zeros(P, dtype=torch.long)
    for s in range(0, M, chunk):
        e = min(s + chunk, M)
        bc = torch.from_numpy(np.ascontiguousarray(BANK[s:e])).float().div_(255)
        sim = (rf @ std_full(bc).t()) / Df + wl * (rl @ D.lowpass(bc, 24).t()) / Dl   # (P, e-s)
        v2, i2 = sim.topk(2, dim=1)
        for p in range(P):
            for val, jj in ((v2[p, 0].item(), s + i2[p, 0].item()), (v2[p, 1].item(), s + i2[p, 1].item())):
                if val > best1[p]:
                    best2[p] = best1[p]; best1[p] = val; nn[p] = jj
                elif val > best2[p]:
                    best2[p] = val
    return nn, best1 - best2   # nn, margin


def build(base, models, tau, wl):
    out = {k: v.clone().float() for k, v in base.items()}
    info = []
    for i in models:
        base_i = base[f"model{i}"].clamp(0, 1).float()
        picks = {}
        for q in (D.real_recon(i), B._ens(i)):
            nn, mg = match(q, wl=wl)
            for p in range(len(nn)):
                if float(mg[p]) >= tau:
                    j = int(nn[p]); picks[j] = max(picks.get(j, 0.0), float(mg[p]))
        if not picks:
            info.append(f"m{i}+0"); continue
        chosen = list(picks.keys())
        C = torch.stack([B.bankimg(j) for j in chosen])
        S = lib.ssim_matrix(C, base_i)
        novel = [k for k in range(len(chosen)) if S[k].max() <= 0.97]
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
    ap.add_argument("--taus", default="0.02")
    ap.add_argument("--wl", type=float, default=1.0)
    ap.add_argument("--prefix", default="fb")
    a = ap.parse_args()
    base = torch.load(a.base, weights_only=False)
    models = [int(x) for x in a.models.split(",")]
    # cache matches once per model, reuse across taus
    cache = {}
    for i in models:
        cache[i] = [match(q, wl=a.wl) for q in (D.real_recon(i), B._ens(i))]
        print("matched model", i, flush=True)
    torch.save(cache, os.path.join(HERE, "_fb_cache.pt"))
    for tau in [float(x) for x in a.taus.split(",")]:
        out = {k: v.clone().float() for k, v in base.items()}
        info = []
        for i in models:
            base_i = base[f"model{i}"].clamp(0, 1).float()
            picks = {}
            for nn, mg in cache[i]:
                for p in range(len(nn)):
                    if float(mg[p]) >= tau:
                        j = int(nn[p]); picks[j] = max(picks.get(j, 0.0), float(mg[p]))
            if not picks:
                info.append(f"m{i}+0"); continue
            chosen = list(picks.keys())
            C = torch.stack([B.bankimg(j) for j in chosen])
            S = lib.ssim_matrix(C, base_i)
            novel = [k for k in range(len(chosen)) if S[k].max() <= 0.97]
            if not novel:
                info.append(f"m{i}+0"); continue
            if len(novel) > 128:
                novel = sorted(novel, key=lambda k: -picks[chosen[k]])[:128]
            Cn = C[novel]
            redund = lib.ssim_matrix(Cn, base_i).max(0).values
            drop = set(redund.argsort(descending=True)[:len(novel)].tolist())
            kept = [s for s in range(128) if s not in drop]
            out[f"model{i}"] = torch.cat([base_i[kept], Cn], 0).clamp(0, 1).float()
            info.append(f"m{i}+{len(novel)}")
        for k, v in out.items():
            assert tuple(v.shape) == (128, 3, 64, 64) and v.min() >= 0 and v.max() <= 1 and torch.isfinite(v).all()
        p = os.path.join(HERE, f"sub_{a.prefix}_tau{tau}.pt")
        torch.save(out, p)
        print(f"tau={tau}: {' '.join(info)} -> {os.path.basename(p)}", flush=True)


if __name__ == "__main__":
    main()
