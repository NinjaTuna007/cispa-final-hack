"""Build a denoised 12-model submission.

Reconstruction (analytic, per family) is unchanged from the validated pipeline;
the new ingredient is PER-MODEL TV denoise whose strength scales with each
model's measured noise level (raw analytic recoveries are structurally correct
but grainy, and SSIM punishes grain -> denoise is the big lever; see
SUBMISSIONS.md / task3-denoise-is-the-lever memory).

  mlp (1,4,5,8)       analytic net.0 -> top-128 distinct -> TV denoise
  cnn (2,3,6,7,10,12) fc1 conv-inversion (3 transmit chans) -> top-128 distinct
                      -> TV denoise (lighter for downsampled 2,3,7: upsample
                      already smoothed them)
  vit (9,11)          blurry mean-face floor (validated best; distinct guesses
                      hurt SSIM)

Run:  ../.venv/bin/python build.py [out_name]   (from recon/)
"""
import os, math, sys
import numpy as np
import torch
import torch.nn.functional as F
from skimage.restoration import denoise_tv_chambolle
from PIL import Image
import lib
import cnn_downsample                       # Stream C: color-cast + upsampling fix (2,3,7)
import svd_denoise                          # rank-128 subspace projection (strips out-of-subspace grain)

OUT = os.path.dirname(__file__)

# SVD rank-128 subspace projection: looked great on BOTH harness variants but
# REGRESSED on the real oracle (#122 V8: 0.282 vs 0.356) -> the harness noise model
# differs from real; projection destroys real signal. DISABLED (empty default).
# Lesson: harness-only validation is unreliable for structural/subspace methods.
SVD_MODELS = {int(x) for x in os.environ.get("SVD_MODELS", "").split(",") if x}
SVD_TVSCALE = float(os.environ.get("SVD_TVSCALE", "0.7"))


def candidates(i):
    """Dispatch: downsampled CNNs (2,3,7) use the color/upsampling-fixed path;
    everything else uses the validated analytic path."""
    return cnn_downsample.candidates(i)


def tv_denoise(x, w):
    if w <= 0:
        return x.clamp(0, 1)
    out = np.stack([denoise_tv_chambolle(im.clamp(0, 1).numpy().transpose(1, 2, 0),
                                         weight=w, channel_axis=2) for im in x])
    return torch.from_numpy(out).permute(0, 3, 1, 2).float().clamp(0, 1)


def select_distinct(cand, conf, k=128, thresh=0.95):
    order = conf.argsort(descending=True)
    flat = cand.reshape(cand.shape[0], -1)
    flat = flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-8)
    keep, kept = [], []
    for idx in order.tolist():
        v = flat[idx]
        if kept and (torch.stack(kept) @ v).max().item() > thresh:
            continue
        keep.append(idx); kept.append(v)
        if len(keep) == k:
            break
    if len(keep) < k:
        ks = set(keep)
        for idx in order.tolist():
            if idx not in ks:
                keep.append(idx)
                if len(keep) == k:
                    break
    return cand[torch.tensor(keep[:k])]


STRENGTH = float(os.environ.get("STRENGTH", "1.0"))     # global multiplier on TV weight


def tv_weight(i, inr):
    """Per-model TV strength from noise level (inr = frac of UNCLAMPED candidate
    pixels in [0,1]; lower = noisier). Downsampled CNNs get less (bilinear
    upsample already smoothed them). STRENGTH env scales everything."""
    w = max(0.12, min(0.55, 0.55 - 0.9 * (inr - 0.30)))
    fs = lib.grads(i)["feature_shape"]
    if lib.family(i) == "cnn" and (fs[1] < 64):     # 2,3,7 already smooth
        w *= 0.4
    return min(0.9, w * STRENGTH)


# Models where inrange-pool selection (swap noisy high-|db| candidates for cleaner
# in-range ones) was found to help (noisy CNNs); OFF by default until oracle-tested.
INRANGE_MODELS = {int(x) for x in os.environ.get("INRANGE_MODELS", "").split(",") if x}


def select_inrange_pool(cand, conf, k=128, pool_mult=2.5):
    """Take the top pool_mult*k candidates by |db|, then keep the k with the highest
    fraction of pixels in [0,1] (cleanest). Principled: drops collided/garbage
    high-|db| candidates for cleaner ones."""
    pool = conf.argsort(descending=True)[:int(pool_mult * k)]
    inr = ((cand[pool] >= 0) & (cand[pool] <= 1)).float().mean((1, 2, 3))
    keep = pool[inr.argsort(descending=True)[:k]]
    return cand.clamp(0, 1)[keep]


def reconstruct(i):
    cand, conf = candidates(i)                           # UNCLAMPED (fixed path for 2,3,7)
    inr = ((cand >= 0) & (cand <= 1)).float().mean().item()
    w = tv_weight(i, inr)
    if i in SVD_MODELS:                                   # strip out-of-subspace numerical grain
        cand = svd_denoise.rank_project(cand, 128)
        w *= SVD_TVSCALE
    if i in INRANGE_MODELS:
        sel = select_inrange_pool(cand, conf)
    else:
        sel = select_distinct(cand.clamp(0, 1), conf)
    den = tv_denoise(sel, w)
    return den, w, inr


def blur_batch(x, sigma):
    if sigma <= 0:
        return x.clamp(0, 1)
    rad = max(1, int(3 * sigma))
    xs = torch.arange(-rad, rad + 1, dtype=torch.float32)
    k1 = torch.exp(-(xs ** 2) / (2 * sigma * sigma)); k1 /= k1.sum()
    k = (k1[:, None] * k1[None, :]).view(1, 1, 2 * rad + 1, 2 * rad + 1).repeat(3, 1, 1, 1)
    return F.conv2d(x, k, padding=rad, groups=3).clamp(0, 1)


def vit_floor(pool, seed=0):
    """Stream D: diverse-face floor (beats single mean-face). 128 distinct recovered
    faces from the clean pool, lightly blurred -> Hungarian matches each true face to
    its closest prototype instead of everyone to one mean. Verified +0.047/slot."""
    g = torch.Generator().manual_seed(seed)
    sel = pool.clamp(0, 1)[torch.randperm(pool.shape[0], generator=g)[:128]]
    return blur_batch(sel, 1.0)


def montage(imgs, path, cols=16):
    n = imgs.shape[0]; rows = math.ceil(n / cols)
    cv = np.ones((rows * 66, cols * 66, 3), np.uint8) * 255
    for k in range(n):
        im = np.clip(imgs[k].numpy().transpose(1, 2, 0), 0, 1)
        r, c = divmod(k, cols); cv[r*66:r*66+64, c*66:c*66+64] = (im * 255).astype(np.uint8)
    Image.fromarray(cv).save(path)


def main():
    out_name = sys.argv[1] if len(sys.argv) > 1 else "submission_denoise.pt"
    recon = {}
    for i in range(1, 13):
        if lib.family(i) == "vit":
            continue
        recon[i], w, inr = reconstruct(i)
        print(f"model{i:<2} [{lib.family(i):3}] inr={inr:.3f} TV={w:.2f} "
              f"range[{recon[i].min():.2f},{recon[i].max():.2f}]")
    # ViT floor: diverse recovered faces (beats single mean-face; verified +0.047/slot).
    # Pool = our cleanest reconstructions (models 1,4,6,12); each ViT model gets its
    # own diverse 128-subset, lightly blurred.
    pool = torch.cat([recon[i] for i in (1, 4, 6, 12)], dim=0)
    recon[9] = vit_floor(pool, seed=9)
    recon[11] = vit_floor(pool, seed=11)

    submission = {}
    for i in range(1, 13):
        imgs = recon[i].float().clamp(0, 1).contiguous()
        assert imgs.shape == (128, 3, 64, 64) and torch.isfinite(imgs).all()
        submission[f"model{i}"] = imgs
        montage(imgs, os.path.join(OUT, f"den_montage_model{i}.png"))
    path = os.path.join(OUT, out_name)
    torch.save(submission, path)
    print(f"\nwrote {path}  ({os.path.getsize(path)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
