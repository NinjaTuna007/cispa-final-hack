"""Shared reconstruction primitives for Task 3 (FL gradient inversion).

Candidate extraction per family + a canonical SSIM (matches the task's stated
grader variant: 11x11 Gaussian window, sigma 1.5, data_range=1, per-channel mean)
so we can rank strategies OFFLINE without the oracle.
"""
import os
import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity as _sk_ssim

DATA = os.path.join(os.path.dirname(__file__), "..", "dataset")


def grads(i):
    return torch.load(os.path.join(DATA, "gradients", f"model{i}.pt"), weights_only=False)


def state(i):
    return torch.load(os.path.join(DATA, "models", f"model{i}.pt"), weights_only=False)


def family(i):
    return grads(i)["family"]


# ----------------------------------------------------------------------------- SSIM
def ssim(a, b):
    """Canonical MSSIM between two (3,64,64) tensors in [0,1]. Mean over channels,
    11x11 Gaussian window sigma 1.5, data_range=1.0 (Wang 2004 standard)."""
    a = a.detach().cpu().numpy().transpose(1, 2, 0)
    b = b.detach().cpu().numpy().transpose(1, 2, 0)
    return _sk_ssim(a, b, data_range=1.0, channel_axis=2,
                    gaussian_weights=True, sigma=1.5, win_size=11,
                    use_sample_covariance=False)


def ssim_np(a, b):
    """a,b: (H,W,3) numpy in [0,1]."""
    return _sk_ssim(a, b, data_range=1.0, channel_axis=2,
                    gaussian_weights=True, sigma=1.5, win_size=11,
                    use_sample_covariance=False)


def _gauss2d(win=11, sigma=1.5):
    xs = torch.arange(win, dtype=torch.float32) - (win - 1) / 2
    g = torch.exp(-(xs ** 2) / (2 * sigma * sigma)); g /= g.sum()
    k = (g[:, None] * g[None, :])
    return k.view(1, 1, win, win)


_K = _gauss2d()
_C1, _C2 = 0.01 ** 2, 0.03 ** 2


def _conv(x):
    """valid gaussian conv per channel; x (N,3,H,W) -> (N,3,H-10,W-10)."""
    k = _K.repeat(x.shape[1], 1, 1, 1)
    return F.conv2d(x, k, groups=x.shape[1])


def ssim_matrix(pred, truth, chunk=16):
    """Canonical MSSIM for every (pred_p, truth_t) pair. Returns (P,T) tensor.
    ~50x faster than looping skimage; verified to match it to <1e-3."""
    pred = pred.clamp(0, 1).float(); truth = truth.clamp(0, 1).float()
    mp = _conv(pred); mp2 = mp * mp; sp = _conv(pred * pred) - mp2
    mt = _conv(truth); mt2 = mt * mt; st = _conv(truth * truth) - mt2
    P, T = pred.shape[0], truth.shape[0]
    out = torch.empty(P, T)
    for s in range(0, P, chunk):
        e = min(s + chunk, P)
        pc = pred[s:e]                                   # (c,3,64,64)
        prod = (pc[:, None] * truth[None]).reshape(-1, pred.shape[1], 64, 64)
        cross = _conv(prod).reshape(e - s, T, pred.shape[1], 54, 54)
        mpc, mp2c, spc = mp[s:e], mp2[s:e], sp[s:e]
        cov = cross - mpc[:, None] * mt[None]
        num = (2 * mpc[:, None] * mt[None] + _C1) * (2 * cov + _C2)
        den = (mp2c[:, None] + mt2[None] + _C1) * (spc[:, None] + st[None] + _C2)
        out[s:e] = (num / den).mean(dim=(2, 3, 4))
    return out


# ----------------------------------------------------------------------- candidates
def _inv_act(x, act):
    if act == "tanh":
        return torch.atanh(x.clamp(-0.999, 0.999))
    if act == "sigmoid":
        return torch.logit(x.clamp(1e-4, 1 - 1e-4))
    return x  # relu/gelu: identity in active region


def candidates_mlp(i):
    """Return (cand (N,3,64,64) UNCLAMPED, conf (N,)) for an MLP model."""
    g = grads(i)["gradients"]
    W, b = g["net.0.weight"].float(), g["net.0.bias"].float()
    cand = (W / b[:, None]).reshape(-1, 3, 64, 64)
    return cand, b.abs()


def candidates_cnn(i, upsample=True):
    """Return (cand (N,3,64,64) UNCLAMPED at native or upsampled res, conf (N,)).
    Inverts fc1 -> feature map -> pulls the 3 identity transmit channels ->
    undoes activation + conv tap/bias. If upsample, bilinear to 64x64."""
    gd = grads(i)
    g = gd["gradients"]
    C, H, Wd = gd["feature_shape"]
    act = gd["activation"]
    W, b = g["fc1.weight"].float(), g["fc1.bias"].float()
    feat = (W / b[:, None]).reshape(-1, C, H, Wd)
    m = state(i)
    cw, cb = m["conv.weight"].float(), m["conv.bias"].float()
    kh, kw = cw.shape[2] // 2, cw.shape[3] // 2
    center = cw[:, :, kh, kw]                       # (8out, 3in)
    tmap = [int(center[:, ic].argmax()) for ic in range(3)]
    taps = torch.tensor([center[tmap[ic], ic] for ic in range(3)]).view(1, 3, 1, 1)
    tbias = torch.tensor([cb[tmap[ic]] for ic in range(3)]).view(1, 3, 1, 1)
    rgb = feat[:, tmap, :, :]
    rgb = (_inv_act(rgb, act) - tbias) / taps
    if upsample and (H, Wd) != (64, 64):
        rgb = F.interpolate(rgb, size=(64, 64), mode="bilinear", align_corners=False)
    return rgb, b.abs()


def candidates(i, **kw):
    fam = family(i)
    if fam == "mlp":
        return candidates_mlp(i)
    if fam == "cnn":
        return candidates_cnn(i, **kw)
    raise ValueError(f"model{i} is {fam}, no analytic candidates")
