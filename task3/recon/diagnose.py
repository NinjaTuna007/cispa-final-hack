"""Diagnose the analytic candidates per model + validate a self-referential SSIM
proxy (we have NO ground truth, so we calibrate offline by using clean recoveries
of a face as a stand-in reference for the noisy ones).

Key questions:
  1. How redundant are candidates? (many neurons -> same face -> averaging denoises)
  2. How noisy is each model's recovery? (high-freq energy)
  3. Does redundancy-averaging / spatial-denoise BEAT raw single candidate,
     measured by SSIM against a held-out clean reference of the same face?
"""
import sys
import numpy as np
import torch
import torch.nn.functional as F
import lib


def gauss_blur(x, sigma):
    # x: (N,3,64,64)
    rad = max(1, int(3 * sigma))
    xs = torch.arange(-rad, rad + 1, dtype=torch.float32)
    k1 = torch.exp(-(xs ** 2) / (2 * sigma ** 2)); k1 /= k1.sum()
    k = (k1[:, None] * k1[None, :]).view(1, 1, 2 * rad + 1, 2 * rad + 1).repeat(3, 1, 1, 1)
    return F.conv2d(x, k, padding=rad, groups=3)


def highfreq_energy(x):
    """std of (img - blur) averaged; a noise proxy."""
    hf = x - gauss_blur(x.clamp(0, 1), 1.0)
    return hf.reshape(x.shape[0], -1).std(dim=1)


def greedy_cluster(cand, conf, thresh):
    """Greedy cosine clustering by descending conf. Returns list of member-index lists."""
    order = conf.argsort(descending=True).tolist()
    flat = cand.reshape(cand.shape[0], -1)
    norm = flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-8)
    cents, members = [], []
    for idx in order:
        v = norm[idx]
        if cents:
            sims = torch.stack(cents) @ v
            j = int(sims.argmax())
            if sims[j].item() >= thresh:
                members[j].append(idx)
                c = norm[[m for m in members[j]]].mean(0)
                cents[j] = c / c.norm().clamp_min(1e-8)
                continue
        cents.append(v.clone()); members.append([idx])
    return members


def diagnose_model(i):
    fam = lib.family(i)
    if fam == "vit":
        print(f"model{i:<2} vit — skip (no analytic)"); return
    cand, conf = lib.candidates(i)
    cl = cand.clamp(0, 1)
    inrange = ((cand >= -0.05) & (cand <= 1.05)).float().mean().item()
    hf = highfreq_energy(cl)
    # redundancy at a few thresholds
    reds = {}
    for t in (0.85, 0.90, 0.95):
        mem = greedy_cluster(cand, conf, t)
        sizes = sorted([len(m) for m in mem], reverse=True)
        n_multi = sum(1 for s in sizes if s >= 3)
        reds[t] = (len(mem), n_multi, sizes[:5])
    print(f"model{i:<2} [{fam}] N={cand.shape[0]} inrange={inrange:.2f} "
          f"hf(noise)={hf.mean():.3f} conf[min={conf.min():.1f},med={conf.median():.1f},max={conf.max():.1f}]")
    for t, (nc, nm, top) in reds.items():
        print(f"        cluster@{t}: {nc} clusters, {nm} with >=3 members, top sizes {top}")

    # -------- self-referential SSIM proxy on clusters with enough members --------
    mem = greedy_cluster(cand, conf, 0.90)
    big = [m for m in mem if len(m) >= 6]
    if len(big) < 5:
        print(f"        (only {len(big)} clusters >=6 members; proxy skipped)"); return
    # methods to compare, each produces ONE image from the TEST half; scored vs
    # reference = mean of the REFERENCE half (clean-ish, held out).
    results = {"single_raw": [], "single_blur0.6": [], "single_blur1.0": [],
               "avg_raw": [], "avg_blur0.6": [], "avg_all_raw": []}
    for m in big[:60]:
        idxs = sorted(m, key=lambda k: -conf[k].item())
        half = len(idxs) // 2
        ref_idx, test_idx = idxs[:half], idxs[half:]
        ref = cand[ref_idx].mean(0).clamp(0, 1)                 # held-out reference
        best_single = cand[test_idx[0]].clamp(0, 1)             # highest-conf test member
        w = conf[torch.tensor(test_idx)].clamp_min(1e-6); w = w / w.sum()
        avg = (cand[test_idx] * w.view(-1, 1, 1, 1)).sum(0).clamp(0, 1)
        w2 = conf[torch.tensor(idxs)].clamp_min(1e-6); w2 = w2 / w2.sum()
        avg_all = (cand[idxs] * w2.view(-1, 1, 1, 1)).sum(0).clamp(0, 1)
        results["single_raw"].append(lib.ssim(best_single, ref))
        results["single_blur0.6"].append(lib.ssim(gauss_blur(best_single[None], 0.6)[0].clamp(0, 1), ref))
        results["single_blur1.0"].append(lib.ssim(gauss_blur(best_single[None], 1.0)[0].clamp(0, 1), ref))
        results["avg_raw"].append(lib.ssim(avg, ref))
        results["avg_blur0.6"].append(lib.ssim(gauss_blur(avg[None], 0.6)[0].clamp(0, 1), ref))
        results["avg_all_raw"].append(lib.ssim(avg_all, ref))
    print(f"        SSIM-to-heldout-ref over {len(results['single_raw'])} clusters:")
    for k, v in results.items():
        print(f"           {k:16} {np.mean(v):.4f}")


if __name__ == "__main__":
    models = [int(x) for x in sys.argv[1:]] or list(range(1, 13))
    for i in models:
        diagnose_model(i)
