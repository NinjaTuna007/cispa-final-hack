"""Feasibility test for the re-identification lookup (STRATEGY.md §7).

For a given model's reconstructions, search a CelebA-64 bank for the nearest image
and report the confidence margin. If exact matches exist, we expect a cluster of
reconstructions whose best match has HIGH ssim and a LARGE top1-top2 gap.

Two-stage matcher:
  1) fast prefilter: per-image standardized cosine over flattened pixels (128 x 202599),
     keep top-K candidates per recon.
  2) refine: grader-SSIM (recon/lib.ssim_matrix) on the shortlist -> best match + margin.

Usage: feas.py <bank_name> <model_idx> [source]
  source: 'analytic' (raw x=dW/db) | 'ens' (learned-refined submission_ens.pt, default)
"""
import os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from recon import lib

HERE = os.path.dirname(__file__)
BANKS = os.path.join(HERE, "datasets/banks")


def load_recons(model_idx, source):
    if source == "analytic":
        cand, conf = lib.candidates(model_idx)          # (N,3,64,64) unclamped
        cand = torch.nan_to_num(cand, 0.0, 0.0, 0.0).clamp(0, 1)
        order = conf.argsort(descending=True)[:128]
        return cand[order].float()
    d = torch.load(os.path.join(HERE, "..", "reverse", "submission_ens.pt"),
                   map_location="cpu", weights_only=False)
    return d[f"model{model_idx}"].float().clamp(0, 1)


def standardize(x):  # x (N,D) -> per-row zero mean unit std
    x = x - x.mean(1, keepdim=True)
    return x / (x.std(1, keepdim=True) + 1e-6)


def match(recons, bank_u8, topk=48, chunk=16384):
    """recons (P,3,64,64) float in [0,1]; bank_u8 (M,3,64,64) uint8.
    Returns per-recon: best_ssim, margin_ssim, best_idx, cos_top1, cos_margin."""
    P = recons.shape[0]
    rv = standardize(recons.reshape(P, -1))                       # (P,D)
    D = rv.shape[1]
    top_val = torch.full((P, topk), -1e9)
    top_idx = torch.zeros((P, topk), dtype=torch.long)
    M = bank_u8.shape[0]
    for s in range(0, M, chunk):
        e = min(s + chunk, M)
        bc = torch.from_numpy(bank_u8[s:e]).float().div_(255).reshape(e - s, D)
        bc = standardize(bc)
        sim = rv @ bc.t()                                         # (P, e-s) cosine*(D)
        cat = torch.cat([top_val, sim], 1)
        cati = torch.cat([top_idx, torch.arange(s, e).expand(P, -1)], 1)
        v, ii = cat.topk(topk, dim=1)
        top_val, top_idx = v, torch.gather(cati, 1, ii)
    # cosine stats
    cos_sorted, _ = top_val.sort(1, descending=True)
    cos_top1 = cos_sorted[:, 0] / D
    cos_margin = (cos_sorted[:, 0] - cos_sorted[:, 1]) / D
    # refine with grader-SSIM on the shortlist
    best_ssim = torch.zeros(P); margin_ssim = torch.zeros(P); best_idx = torch.zeros(P, dtype=torch.long)
    for p in range(P):
        idx = top_idx[p]
        cand = torch.from_numpy(bank_u8[idx.numpy()]).float().div_(255)
        s = lib.ssim_matrix(recons[p:p+1], cand)[0]              # (topk,)
        sv, si = s.sort(descending=True)
        best_ssim[p] = sv[0]; margin_ssim[p] = sv[0] - sv[1]; best_idx[p] = idx[si[0]]
    return best_ssim, margin_ssim, best_idx, cos_top1, cos_margin


def montage(recons, bank_u8, idx, best_ssim, path, n=24):
    from PIL import Image
    order = best_ssim.argsort(descending=True)[:n]
    rows = []
    for p in order.tolist():
        r = (recons[p].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        m = bank_u8[int(idx[p])].transpose(1, 2, 0)
        gap = np.full((64, 4, 3), 255, np.uint8)
        rows.append(np.concatenate([r, gap, m], 1))
    grid = np.concatenate([np.concatenate([rows[i] for i in range(k, min(k+6, len(rows)))], 1)
                           for k in range(0, len(rows), 6)], 0)
    Image.fromarray(grid).save(path)
    print("montage ->", path, "(left=recon, right=best CelebA match; sorted by ssim)")


def main():
    bank_name = sys.argv[1] if len(sys.argv) > 1 else "crop178"
    model_idx = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    source = sys.argv[3] if len(sys.argv) > 3 else "ens"
    bank = np.load(os.path.join(BANKS, f"{bank_name}.npy"), mmap_mode="r")
    recons = load_recons(model_idx, source)
    t0 = time.time()
    bs, ms, bi, ct, cm = match(recons, bank)
    print(f"\n== model{model_idx} vs bank '{bank_name}' (source={source}) "
          f"[{time.time()-t0:.0f}s] ==")
    print(f"best-match SSIM:  mean {bs.mean():.3f}  max {bs.max():.3f}  "
          f">0.7: {(bs>0.7).sum().item()}/128  >0.85: {(bs>0.85).sum().item()}/128")
    print(f"SSIM margin(1-2): mean {ms.mean():.3f}  max {ms.max():.3f}  "
          f">0.1: {(ms>0.1).sum().item()}/128")
    print(f"cos top1: mean {ct.mean():.3f} max {ct.max():.3f} | cos margin mean {cm.mean():.4f} max {cm.max():.4f}")
    montage(recons, bank, bi, bs, os.path.join(HERE, f"match_{bank_name}_m{model_idx}_{source}.png"))


if __name__ == "__main__":
    main()
