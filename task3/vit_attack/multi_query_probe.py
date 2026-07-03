"""Does MULTI-QUERY shortlist union lift recall past the single-query pixel ceiling?

The shortlist bottleneck is recon noise: 45% of the time the exact source isn't in
top-128 by pixel-cosine of THE recon. But the analytic attack recovers each face on
MANY neurons, each with INDEPENDENT noise. If we query with several independent views
of a face and UNION their shortlists, the true source lands in the union more often.

We test, on the calibrated replica (ground truth known), recall@k for:
  single   : the deployed recon (top-conf member)               [baseline = pixel]
  union-R  : recon + its M-1 nearest OTHER candidates (cosine),  REALIZABLE (no GT)
  union-C  : recon + M-1 same-face candidates chosen by GT SSIM, CEILING (uses GT)

If union-C >> single, the lever has headroom; if union-R ~ union-C, we can capture it.

Run: .venv/bin/python vit_attack/multi_query_probe.py 1,4,6,8,5,12 [M]
"""
import os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "recon"))
sys.path.insert(0, os.path.join(HERE, ".."))
import lib
from recon import replica
from lookup import discriminate as D

BANK = D.BANK
M = BANK.shape[0]


def px(imgs, k=24):
    y = F.interpolate(imgs, size=(k, k), mode="area").reshape(imgs.shape[0], -1)
    y = y - y.mean(1, keepdim=True)
    return y / (y.std(1, keepdim=True) + 1e-6)


def build_bank_px(k=24, chunk=16384):
    V = torch.empty(M, 3 * k * k)
    for s in range(0, M, chunk):
        e = min(s + chunk, M)
        bc = torch.from_numpy(np.ascontiguousarray(BANK[s:e])).float().div_(255)
        V[s:e] = px(bc, k)
    return V


def gen(i, seed=0):
    """Calibrated replica. Return cand pool (Nrows,3,64,64), conf, faces(128), true_idx(128)."""
    torch.manual_seed(seed)
    idx = torch.randperm(M)[:128].sort().values
    faces = torch.from_numpy(np.ascontiguousarray(BANK[idx.numpy()])).float().div(255)
    labels = torch.randint(0, 200, (128,))
    _, cand, conf = replica.make_synth(i, faces, labels, calibrate=True, seed=seed + 1)
    cand = torch.nan_to_num(cand, 0., 0., 0.).clamp(0, 1)
    return cand, conf, faces, idx


def ranks_of(qvecs, Vbank, true_idx):
    """rank of each true source under each query vec (P,)."""
    sims = qvecs @ Vbank.t()
    order = sims.argsort(1, descending=True)
    return torch.tensor([(order[p] == true_idx[p]).nonzero()[0, 0].item()
                         if (order[p] == true_idx[p]).any() else M
                         for p in range(qvecs.shape[0])])


def probe(i, Vbank, Mv=3, seed=0):
    cand, conf, faces, true_bank = gen(i, seed)
    # deployed selection: top-128 by conf, Hungarian-pair to faces
    order = conf.argsort(descending=True)[:128]
    recon = cand[order]
    S = lib.ssim_matrix(recon, faces)
    r, c = linear_sum_assignment(-S.numpy())
    # aligned by slot t: recon_a[t] ~ face index face_i[t], true source true_a[t]
    recon_a = recon[r]
    face_i = torch.as_tensor(c)                          # column in `faces`
    true_a = true_bank[face_i]
    cv = px(cand)                                        # (Nrows,d) pool cosine keys
    recon_v = px(recon_a)                                # (128,d)
    single = ranks_of(recon_v, Vbank, true_a)
    # SSIM of every pool candidate to every true face (for the ceiling views)
    Scf = lib.ssim_matrix(cand, faces)                  # (Nrows,128)
    simc = recon_v @ cv.t()                              # (128,Nrows) realizable keys
    unionR = single.clone(); unionC = single.clone()
    for t in range(128):
        # realizable: recon + nearest OTHER pool cands (same-face-ish, exclude dup)
        sc = simc[t]
        sib = [j for j in sc.argsort(descending=True).tolist()
               if 0.5 < sc[j].item() < 0.985][:Mv - 1]
        vR = torch.stack([recon_v[t]] + [cv[j] for j in sib])
        unionR[t] = ranks_of(vR, Vbank, true_a[t:t+1].repeat(vR.shape[0])).min()
        # ceiling: recon + top same-face cands by GT SSIM to this true face
        col = Scf[:, int(face_i[t])]
        gtv = [j for j in col.argsort(descending=True).tolist()][:Mv]  # includes the recon itself
        vC = px(cand[gtv])
        unionC[t] = ranks_of(vC, Vbank, true_a[t:t+1].repeat(vC.shape[0])).min()
    return single, unionR, unionC


def recall(ranks, ks=(1, 32, 128, 512)):
    return {k: float((ranks < k).float().mean()) for k in ks}


if __name__ == "__main__":
    models = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "1,4,6,8,5,12").split(",")]
    Mv = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    print("building pixel bank (once)...", flush=True); t0 = time.time()
    Vbank = build_bank_px()
    print(f"  ready ({time.time()-t0:.0f}s)\n", flush=True)
    print(f"{'model':<7}{'@k':>5}{'single':>9}{'unionR':>9}{'unionC':>9}{'ΔR':>7}{'ΔC':>7}")
    for i in models:
        single, unionR, unionC = probe(i, Vbank, Mv)
        rs, ru, rc = recall(single), recall(unionR), recall(unionC)
        for k in (32, 128, 512):
            print(f"model{i:<2}{k:>5}{rs[k]:>9.3f}{ru[k]:>9.3f}{rc[k]:>9.3f}"
                  f"{ru[k]-rs[k]:>+7.3f}{rc[k]-rs[k]:>+7.3f}", flush=True)
        print(flush=True)
