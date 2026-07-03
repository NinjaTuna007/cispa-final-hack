"""Refiner networks: map a noisy analytic reconstruction (3x64x64) to a clean
face (3x64x64). Same architecture serves the denoising (full-res models) and the
super-resolution (downsampled CNNs) cases — the input is always a 64x64 image
(the analytic attack bilinear-upsamples the downsampled models before we see it).

Key design for the heavy-noise regime: the raw candidate is ~0 SSIM; a plain
Gaussian/TV smooth already reaches ~0.30. So we (a) feed the net a Gaussian-
smoothed GUIDANCE channel alongside the noisy input, and (b) anchor its residual
to that smoothed base. The net therefore starts at the smoothing baseline and
only has to ADD BACK detail — it can match smoothing trivially and has headroom
to beat it, instead of relearning to smooth from scratch.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _gauss_kernel(sigma):
    rad = max(1, int(3 * sigma))
    xs = torch.arange(-rad, rad + 1, dtype=torch.float32)
    k1 = torch.exp(-(xs ** 2) / (2 * sigma * sigma)); k1 /= k1.sum()
    return (k1[:, None] * k1[None, :]).view(1, 1, 2 * rad + 1, 2 * rad + 1), rad


def _logit(x, eps=1e-4):
    x = x.clamp(eps, 1 - eps)
    return torch.log(x) - torch.log1p(-x)


def _gn(c):
    return nn.GroupNorm(min(8, c), c)


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), _gn(cout), nn.SiLU(),
            nn.Conv2d(cout, cout, 3, padding=1), _gn(cout), nn.SiLU(),
        )

    def forward(self, x):
        return self.net(x)


class UNetRefiner(nn.Module):
    def __init__(self, base=48, anchor="guide", guide_sigma=2.0):
        super().__init__()
        assert anchor in ("guide", "input", "none")
        self.anchor = anchor
        self.guide_sigma = guide_sigma
        k, rad = _gauss_kernel(guide_sigma)
        self.register_buffer("gk", k.repeat(3, 1, 1, 1))
        self.grad = rad
        b = base
        self.in_conv = ConvBlock(6, b)                  # [noisy, guide]
        self.down1 = ConvBlock(b, b * 2)
        self.down2 = ConvBlock(b * 2, b * 4)
        self.mid = ConvBlock(b * 4, b * 4)
        self.up2 = ConvBlock(b * 4 + b * 4, b * 2)
        self.up1 = ConvBlock(b * 2 + b * 2, b)
        self.out_conv = nn.Conv2d(b + b, 3, 3, padding=1)
        self.pool = nn.MaxPool2d(2)

    def guide(self, x):
        return F.conv2d(x, self.gk, padding=self.grad, groups=3)

    def forward(self, x):
        g = self.guide(x)
        x0 = self.in_conv(torch.cat([x, g], 1))         # 64, b
        x1 = self.down1(self.pool(x0))                  # 32, 2b
        x2 = self.down2(self.pool(x1))                  # 16, 4b
        m = self.mid(self.pool(x2))                     # 8, 4b
        m = F.interpolate(m, scale_factor=2, mode="nearest")
        u2 = self.up2(torch.cat([m, x2], 1))
        u2 = F.interpolate(u2, scale_factor=2, mode="nearest")
        u1 = self.up1(torch.cat([u2, x1], 1))
        u1 = F.interpolate(u1, scale_factor=2, mode="nearest")
        out = self.out_conv(torch.cat([u1, x0], 1))
        if self.anchor == "guide":
            return torch.sigmoid(out + _logit(g))
        if self.anchor == "input":
            return torch.sigmoid(out + _logit(x))
        return torch.sigmoid(out)


def build(kind="unet", **kw):
    if kind == "unet":
        return UNetRefiner(**kw)
    raise ValueError(kind)
