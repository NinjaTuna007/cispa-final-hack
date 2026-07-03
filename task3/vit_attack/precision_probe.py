"""Decompose the exact-photo precision bottleneck (Lever 1) — offline, read-only.

On the REAL-NOISE-CALIBRATED replica (ground-truth known: private faces are drawn
FROM the bank, so the exact source index is known), for each model we measure:

  shortlist_recall@k : is the TRUE source among the top-k cosine-lowpass neighbours?
                       (if low -> need a better shortlist EMBEDDING, the hard case)
  rerank_recall@1    : given a top-128 cosine shortlist, does the rerank metric pick
                       the exact source? compared across metrics:
                         cos      - cosine only (no rerank; current shortlist top-1)
                         ssim     - grader-SSIM @64 (CURRENT matcher)
                         ncc      - NCC on 24x24 smoothed
                         fuse     - z(cos)+z(ssim)
  Also a STRESS setting (1.5x noise) — a matcher that keeps recall under extra noise
  is the one that will transfer to the (noisier-than-calibrated) real gradient.

Relative comparison across metrics is trustworthy even though ABSOLUTE recall is
optimistic (calibrated synthetic is still cleaner than real). The winner metric =
the precision upgrade to deploy.

Run: .venv/bin/python vit_attack/precision_probe.py 1,4,6,8,5,12,3
"""
import os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "recon"))
sys.path.insert(0, os.path.join(HERE, ".."))
import lib
from recon import replica
from lookup import discriminate as D

BANK = D.BANK
M = BANK.shape[0]


def lowpass_vecs(imgs, k):
    y = F.interpolate(imgs, size=(k, k), mode="area").reshape(imgs.shape[0], -1)
    y = y - y.mean(1, keepdim=True)
    return y / (y.std(1, keepdim=True) + 1e-6)


def build_bank_lp(k=24, chunk=16384):
    """Precompute standardized low-pass bank vectors once (reused across models)."""
    V = torch.empty(M, 3 * k * k)
    for s in range(0, M, chunk):
        e = min(s + chunk, M)
        bc = torch.from_numpy(np.ascontiguousarray(BANK[s:e])).float().div_(255)
        V[s:e] = lowpass_vecs(bc, k)
    return V


def bankimg(js):
    return torch.from_numpy(np.ascontiguousarray(BANK[js])).float().div_(255)


def calibrated_recon(i, noise_mult, n=128, seed=0):
    """Replica recon (analytic candidate, calibrated to real noise) + true bank idx."""
    torch.manual_seed(seed)
    idx = torch.randperm(M)[:n].sort().values
    faces = bankimg(idx.numpy())
    labels = torch.randint(0, 200, (n,))
    gdict, cand, conf = replica.make_synth(i, faces, labels, calibrate=True, seed=seed + 1)
    if noise_mult != 1.0:  # extra stress noise on top of the calibration
        torch.manual_seed(seed + 7)
        cand = cand + (noise_mult - 1.0) * 0.5 * torch.randn_like(cand)
    cand = torch.nan_to_num(cand, 0., 0., 0.)
    order = conf.argsort(descending=True)[:n]
    recon = cand[order].clamp(0, 1)
    # pair each recon slot to its closest true face (as the deployed pipeline does)
    S = lib.ssim_matrix(recon, faces)
    from scipy.optimize import linear_sum_assignment
    r, c = linear_sum_assignment(-S.numpy())
    paired_true = torch.zeros(n, dtype=torch.long)
    paired_true[r] = idx[c]
    return recon, paired_true


def probe(i, Vlp, k=24, noise_mult=1.0, topk=128, seed=0):
    recon, true_idx = calibrated_recon(i, noise_mult, seed=seed)
    rv = lowpass_vecs(recon, k)
    Dm = rv.shape[1]
    sim = (rv @ Vlp.t()) / Dm                              # (128, M) cosine
    # shortlist recall: rank of true source in cosine order
    order = sim.argsort(dim=1, descending=True)
    ranks = torch.zeros(128, dtype=torch.long)
    for p in range(128):
        pos = (order[p] == true_idx[p]).nonzero()
        ranks[p] = pos[0, 0].item() if len(pos) else M
    sr = {kk: float((ranks < kk).float().mean()) for kk in (1, 32, 128, 512)}
    # rerank within top-`topk` cosine shortlist
    shortlist = order[:, :topk]                            # (128, topk)
    in_sl = torch.tensor([bool((shortlist[p] == true_idx[p]).any()) for p in range(128)])
    metrics = {}
    hit = {m: 0 for m in ("cos", "ssim", "ncc", "fuse")}
    for p in range(128):
        sl = shortlist[p]
        cimg = bankimg(sl.numpy())                         # (topk,3,64,64)
        cos_s = sim[p, sl]
        ss = lib.ssim_matrix(recon[p:p+1], cimg)[0]
        # NCC on 24x24 smoothed
        rv24 = lowpass_vecs(recon[p:p+1], 24)[0]
        cc24 = lowpass_vecs(cimg, 24)
        ncc_s = (cc24 @ rv24) / rv24.shape[0]
        z = lambda t: (t - t.mean()) / (t.std() + 1e-6)
        fuse_s = z(cos_s) + z(ss)
        picks = {"cos": cos_s.argmax(), "ssim": ss.argmax(),
                 "ncc": ncc_s.argmax(), "fuse": fuse_s.argmax()}
        for m, a in picks.items():
            if int(sl[a]) == int(true_idx[p]):
                hit[m] += 1
    rr = {m: hit[m] / 128 for m in hit}
    return sr, float(in_sl.float().mean()), rr


if __name__ == "__main__":
    models = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "1,4,6,8,5,12,3").split(",")]
    print("building low-pass bank (once)...", flush=True)
    t0 = time.time()
    Vlp = build_bank_lp(k=24)
    print(f"  bank ready ({time.time()-t0:.0f}s)\n", flush=True)
    print(f"{'model':<7}{'noise':>6}{'sl@32':>7}{'sl@128':>8}{'inSL':>6}"
          f"{'rr_cos':>8}{'rr_ssim':>9}{'rr_ncc':>8}{'rr_fuse':>9}")
    for i in models:
        for nm in (1.0, 1.5):
            sr, insl, rr = probe(i, Vlp, noise_mult=nm)
            print(f"model{i:<2}{nm:>6.1f}{sr[32]:>7.2f}{sr[128]:>8.2f}{insl:>6.2f}"
                  f"{rr['cos']:>8.2f}{rr['ssim']:>9.2f}{rr['ncc']:>8.2f}{rr['fuse']:>9.2f}",
                  flush=True)
        print(flush=True)
