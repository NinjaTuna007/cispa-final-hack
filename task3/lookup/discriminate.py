"""Present-vs-absent discriminator (STRATEGY.md §7).

The confidence signal robust to reconstruction noise is the LOW-PASS COSINE of the NN
(not full-res SSIM, which recon grain destroys). We characterise three regimes on the
SAME model + noise level and compare where the REAL reconstructions fall:

  A) POSITIVE replica: private faces ARE crop178 CelebA members -> exact image present.
  B) NEGATIVE replica: same faces, but the exact source index is EXCLUDED from the
     search (identity-siblings still present) -> "same distribution, exact image absent".
  C) REAL: our real analytic recon on the true gradient, searched over the full bank.

If REAL's (cos_top1, cos_margin) looks like (A) -> private images are in CelebA and the
swap will land. If it looks like (B) -> only similar faces exist; swapping would hurt.
"""
import os, sys
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "recon"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from recon import replica, lib

HERE = os.path.dirname(__file__)
BANK = np.load(os.path.join(HERE, "datasets/banks/crop178.npy"), mmap_mode="r")
M = BANK.shape[0]


def lowpass(x, k=24):
    y = F.interpolate(x, size=(k, k), mode="area").reshape(x.shape[0], -1)
    y = y - y.mean(1, keepdim=True)
    return y / (y.std(1, keepdim=True) + 1e-6)


def match(recons, k=24, chunk=16384, exclude=None):
    """Return nn_idx, cos_top1, cos_margin (cosine in [-1,1]). exclude: (P,) true idx to mask."""
    P = recons.shape[0]
    rv = lowpass(recons, k); D = rv.shape[1]
    best1 = torch.full((P,), -1e9); best2 = torch.full((P,), -1e9); nn = torch.zeros(P, dtype=torch.long)
    for s in range(0, M, chunk):
        e = min(s + chunk, M)
        bc = torch.from_numpy(np.ascontiguousarray(BANK[s:e])).float().div_(255)
        sim = (rv @ lowpass(bc, k).t()) / D                          # (P, e-s)
        if exclude is not None:
            for p in range(P):
                j = exclude[p].item()
                if s <= j < e:
                    sim[p, j - s] = -1e9
        v2, i2 = sim.topk(2, dim=1)
        # merge running best two with this chunk's best two
        for p in range(P):
            for val, jj in ((v2[p, 0].item(), s + i2[p, 0].item()), (v2[p, 1].item(), s + i2[p, 1].item())):
                if val > best1[p]:
                    best2[p] = best1[p]; best1[p] = val; nn[p] = jj
                elif val > best2[p]:
                    best2[p] = val
    return nn, best1, best1 - best2


def recon_for(i, n=128, seed=0):
    """Return (recon, true_idx, faces). Private faces sampled from the bank."""
    torch.manual_seed(seed)
    idx = torch.randperm(M)[:n].sort().values
    faces = torch.from_numpy(np.ascontiguousarray(BANK[idx.numpy()])).float().div_(255)
    labels = torch.randint(0, 200, (n,))
    _, cand, conf = replica.make_synth(i, faces, labels, calibrate=True, seed=seed + 1)
    cand = torch.nan_to_num(cand, 0., 0., 0.)
    # align candidates to faces via the conf-selected top-n then Hungarian to faces
    order = conf.argsort(descending=True)[:n]
    recon = cand[order].clamp(0, 1)
    # pair each recon to its closest true face so 'exclude' can mask the right source
    S = lib.ssim_matrix(recon, faces)
    from scipy.optimize import linear_sum_assignment
    r, c = linear_sum_assignment(-S.numpy())
    paired_true = torch.zeros(n, dtype=torch.long)
    paired_true[r] = idx[c]
    return recon, paired_true, faces


def real_recon(i, n=128):
    cand, conf = lib.candidates(i)
    cand = torch.nan_to_num(cand, 0., 0., 0.).clamp(0, 1)
    return cand[conf.argsort(descending=True)[:n]].float()


def stats(name, top1, margin):
    q = lambda t, p: float(np.percentile(t.numpy(), p))
    print(f"{name:<26} cos_top1[med={q(top1,50):.3f} p90={q(top1,90):.3f}]  "
          f"cos_margin[med={q(margin,50):.4f} p75={q(margin,75):.4f} p90={q(margin,90):.4f}]  "
          f">.05:{int((margin>0.05).sum()):>3}/128")


def main():
    models = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["1", "4", "6", "12"])]
    for i in models:
        print(f"\n===== model{i} =====")
        recon, true_idx, faces = recon_for(i)
        nn_p, t1_p, mg_p = match(recon)                              # positive: exact present
        nn_n, t1_n, mg_n = match(recon, exclude=true_idx)            # negative: exact masked
        recall = np.mean([nn_p[p].item() == true_idx[p].item() for p in range(128)])
        rr = real_recon(i)
        nn_r, t1_r, mg_r = match(rr)                                 # real recon
        print(f"  replica recall@1 (exact source found): {recall:.2f}")
        stats("A) POSITIVE (present)", t1_p, mg_p)
        stats("B) NEGATIVE (absent) ", t1_n, mg_n)
        stats("C) REAL recon        ", t1_r, mg_r)


if __name__ == "__main__":
    main()
