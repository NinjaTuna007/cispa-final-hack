"""Can we CAPTURE the multi-query ceiling without ground truth?

v1 showed: unioning same-face recon views lifts recall +0.10-0.27 (MLPs), but
nearest-neighbour sibling selection at 24x24 captured NONE — same-face views are
decorrelated by independent noise (mutual cosine < 0.5). Fix: select siblings in a
HEAVY-LOWPASS space (k=6/8/12) where high-freq noise is suppressed and shared face
structure re-correlates. If a coarse key finds the siblings, union recall -> ceiling.

Reports single / union@coarse{6,8,12} / ceiling(GT), recall@128.
Run: .venv/bin/python vit_attack/multi_query_v2.py 1,4,8,6 3
"""
import os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import multi_query_probe as mq
lib, replica, BANK, M, px = mq.lib, mq.replica, mq.BANK, mq.M, mq.px


def coarse(imgs, k):
    y = F.interpolate(imgs, size=(k, k), mode="area").reshape(imgs.shape[0], -1)
    y = y - y.mean(1, keepdim=True)
    return y / (y.std(1, keepdim=True) + 1e-6)


def probe2(i, Vbank, Mv=3, coarse_ks=(6, 8, 12), seed=0):
    cand, conf, faces, true_bank = mq.gen(i, seed)
    order = conf.argsort(descending=True)[:128]
    recon = cand[order]
    S = lib.ssim_matrix(recon, faces)
    r, c = linear_sum_assignment(-S.numpy())
    recon_a = recon[r]; face_i = torch.as_tensor(c); true_a = true_bank[face_i]
    recon_v = px(recon_a)                                    # 24x24 bank-match key
    cand_v = px(cand)
    single = mq.ranks_of(recon_v, Vbank, true_a)
    Scf = lib.ssim_matrix(cand, faces)
    out = {"single": single, "ceil": single.clone()}
    keys = {k: (coarse(recon_a, k), coarse(cand, k)) for k in coarse_ks}
    for k in coarse_ks:
        out[f"c{k}"] = single.clone()
    for t in range(128):
        # ceiling: GT same-face top-Mv by SSIM to the true face
        gt = Scf[:, int(face_i[t])].argsort(descending=True)[:Mv].tolist()
        vC = px(cand[gt])
        out["ceil"][t] = mq.ranks_of(vC, Vbank, true_a[t:t+1].repeat(len(gt))).min()
        # realizable: siblings by coarse-key cosine to the recon
        for k in coarse_ks:
            rk, ck = keys[k]
            sim = ck @ rk[t]                                 # (Nrows,) coarse cosine
            sib = [j for j in sim.argsort(descending=True).tolist() if sim[j] < 0.999][:Mv - 1]
            vR = torch.cat([recon_v[t:t+1], cand_v[sib]], 0)
            out[f"c{k}"][t] = mq.ranks_of(vR, Vbank, true_a[t:t+1].repeat(vR.shape[0])).min()
    return out


if __name__ == "__main__":
    models = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "1,4,8,6").split(",")]
    Mv = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    print("building pixel bank...", flush=True); Vbank = mq.build_bank_px()
    rec = lambda t: float((t < 128).float().mean())
    print(f"\n{'model':<7}{'single':>8}{'c6':>8}{'c8':>8}{'c12':>8}{'ceiling':>9}   (recall@128)")
    for i in models:
        o = probe2(i, Vbank, Mv)
        print(f"model{i:<2}{rec(o['single']):>8.3f}{rec(o['c6']):>8.3f}{rec(o['c8']):>8.3f}"
              f"{rec(o['c12']):>8.3f}{rec(o['ceil']):>9.3f}", flush=True)
