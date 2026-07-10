"""Sweep denoise methods + strengths on the synthetic replica, measured by TRUE
Hungarian-matched SSIM. Also injects extra noise to match the REAL candidates'
out-of-range fraction, so tuning is calibrated to reality (real is noisier)."""
import sys
import numpy as np
import torch
import torch.nn.functional as F
from skimage.restoration import (denoise_tv_chambolle, denoise_bilateral,
                                 denoise_wavelet)
import lib, replica


def gauss(x, s):
    if s <= 0:
        return x
    rad = max(1, int(3 * s))
    xs = torch.arange(-rad, rad + 1, dtype=torch.float32)
    k1 = torch.exp(-(xs ** 2) / (2 * s * s)); k1 /= k1.sum()
    k = (k1[:, None] * k1[None, :]).view(1, 1, 2 * rad + 1, 2 * rad + 1).repeat(3, 1, 1, 1)
    return F.conv2d(x, k, padding=rad, groups=3)


def tv(x, wt):
    out = np.stack([denoise_tv_chambolle(im.numpy().transpose(1, 2, 0), weight=wt, channel_axis=2)
                    for im in x])
    return torch.from_numpy(out).permute(0, 3, 1, 2).float()


def bilat(x, sc):
    out = np.stack([denoise_bilateral(im.clamp(0, 1).numpy().transpose(1, 2, 0),
                                      sigma_color=sc, sigma_spatial=2, channel_axis=2)
                    for im in x])
    return torch.from_numpy(out).permute(0, 3, 1, 2).float()


def wavelet(x):
    out = np.stack([denoise_wavelet(im.clamp(0, 1).numpy().transpose(1, 2, 0),
                                    channel_axis=2, rescale_sigma=True) for im in x])
    return torch.from_numpy(out).permute(0, 3, 1, 2).float()


def match_noise(cand, real_inrange):
    """Add heavy-tailed noise to synthetic candidates until their in-[0,1]
    fraction matches the real candidates' (real is noisier)."""
    cur = ((cand >= 0) & (cand <= 1)).float().mean().item()
    if cur <= real_inrange:
        return cand
    torch.manual_seed(1)
    base = torch.randn_like(cand)
    lo, hi = 0.0, 3.0
    for _ in range(20):
        a = (lo + hi) / 2
        n = ((cand + a * base >= 0) & (cand + a * base <= 1)).float().mean().item()
        if n > real_inrange:
            lo = a
        else:
            hi = a
    return cand + a * base


def run(i, faces, calibrate=True):
    labels = torch.randint(0, 200, (128,))
    gdict = replica.synth_gradients(i, faces, labels)
    cand, conf = replica.attack(i, gdict)
    if calibrate:
        real_inr = ((lib.candidates(i)[0] >= 0) & (lib.candidates(i)[0] <= 1)).float().mean().item()
        cand = match_noise(cand, real_inr)
    order = conf.argsort(descending=True)[:128]
    base = cand[order].clamp(0, 1)

    def score(imgs):
        return replica.hungarian_ssim(imgs.clamp(0, 1), faces)[0]

    rows = [("raw", score(base))]
    for s in (0.9, 1.4, 1.7, 2.0, 2.4):
        rows.append((f"gauss{s}", score(gauss(base, s))))
    for w in (0.2, 0.35, 0.5, 0.7, 0.9):
        rows.append((f"tv{w}", score(tv(base, w))))
    rows.append(("wavelet", score(wavelet(base))))
    best = max(rows, key=lambda r: r[1])
    print(f"model{i:<2} [{lib.grads(i)['family']}] calibrated={calibrate}  "
          f"real_inr={real_inr if calibrate else '-'}")
    for nm, sc in rows:
        star = " <=" if nm == best[0] else ""
        print(f"      {nm:10} {sc:.4f}{star}")


if __name__ == "__main__":
    import os
    torch.manual_seed(0)
    faces = torch.load("celeba64.pt")[:128]
    cal = os.environ.get("CAL", "1") == "1"
    for i in [int(x) for x in sys.argv[1:]] or [1, 6]:
        run(i, faces, calibrate=cal)
