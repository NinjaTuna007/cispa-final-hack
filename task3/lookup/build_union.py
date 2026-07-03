"""Monotonic-ADD the learned encoder's confident matches onto v19 (union of matchers).

The encoder finds DIFFERENT true images than cosine, so adding its confident swaps to v19's
cosine-based swaps raises coverage -> more exact/real-face swaps. Aggressive on low-base models
(any real-face match >= their ~0.35-0.42 base), moderate on crisp. Rank-safe monotonic add.
"""
import os, sys, argparse
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "recon"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from recon import lib
from lookup import discriminate as D, build_swap as B
from lookup.embed_bank_retr import load_enc

HERE = os.path.dirname(__file__)
# encoder emb top1-top2 margin gate per model (low-base -> aggressive)
TAU = {2: 0.01, 5: 0.01, 10: 0.008, 12: 0.01, 1: 0.025, 4: 0.04, 6: 0.02, 8: 0.02}
K = 128


def enc_picks(i, enc, be, dev, tau):
    picks = {}
    for q in (D.real_recon(i), B._ens(i)):
        with torch.no_grad():
            qe = enc(q.to(dev)).cpu()
        sims = qe @ be.t()
        v, ti = sims.topk(K, dim=1)
        mg = v[:, 0] - v[:, 1]
        for p in range(q.shape[0]):
            if mg[p] <= tau:
                continue
            cand = torch.from_numpy(np.ascontiguousarray(D.BANK[ti[p].numpy()])).float().div_(255)
            s = lib.ssim_matrix(q[p:p + 1], cand)[0]
            j = int(ti[p][s.argmax()])
            picks[j] = max(picks.get(j, 0.0), float(mg[p]))
    return picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(HERE, "submission_lookup_v19.pt"))
    ap.add_argument("--out", default=os.path.join(HERE, "sub_union.pt"))
    ap.add_argument("--models", default="1,2,4,5,6,8,10,12")
    a = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    enc = load_enc(os.path.join(HERE, "ckpt", "retr_enc.pt"), dev)
    be = torch.from_numpy(np.load(os.path.join(HERE, "datasets", "bank_retr_emb.npy")))
    base = torch.load(a.base, weights_only=False)
    out = {k: v.clone().float() for k, v in base.items()}
    for i in [int(x) for x in a.models.split(",")]:
        base_i = base[f"model{i}"].clamp(0, 1).float()
        picks = enc_picks(i, enc, be, dev, TAU[i])
        if not picks:
            print(f"model{i}: +0", flush=True); continue
        chosen = list(picks.keys())
        C = torch.stack([B.bankimg(j) for j in chosen])
        S = lib.ssim_matrix(C, base_i)
        novel = [k for k in range(len(chosen)) if S[k].max() <= 0.97]
        if len(novel) > 128:
            novel = sorted(novel, key=lambda k: -picks[chosen[k]])[:128]
        if not novel:
            print(f"model{i}: +0 (all in base)", flush=True); continue
        Cn = C[novel]
        redund = lib.ssim_matrix(Cn, base_i).max(0).values
        drop = set(redund.argsort(descending=True)[:len(novel)].tolist())
        kept = [s for s in range(128) if s not in drop]
        out[f"model{i}"] = torch.cat([base_i[kept], Cn], 0).clamp(0, 1).float()
        print(f"model{i}: +{len(novel)} encoder swaps", flush=True)
    torch.save(out, a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
