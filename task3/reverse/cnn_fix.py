"""Color/upsampler-fixed analytic front-end for the downsampled CNNs (2,3,7).

Ported (self-contained, no import of recon/cnn_downsample which a teammate edits)
from the Stream-C fix: instead of dividing the transmit channels by the conv
center-tap only, invert the full 3x3 spatial-sum color matrix (fixes the magenta
cast + cross-channel leakage), and use the per-model best upsampler (bicubic for
16x16 models 2,7; bilinear for 8x8 model 3). Works on a gradient dict so it serves
BOTH the real gradient and the synthetic replica — needed to train a refiner on
this better front-end.
"""
import torch
import torch.nn.functional as F
import lib   # recon/lib on path

CONFIG = {2: ("center", "bicubic"), 3: ("full", "bilinear"), 7: ("full", "bicubic")}
DEFAULT = ("full", "bicubic")


def transmit(i):
    m = lib.state(i)
    cw, cb = m["conv.weight"].float(), m["conv.bias"].float()
    center = cw[:, :, cw.shape[2] // 2, cw.shape[3] // 2]
    tmap = [int(center[:, ic].argmax()) for ic in range(3)]
    M = torch.stack([cw[tmap[oc]].sum(dim=(1, 2)) for oc in range(3)])   # (out,in)
    ctap = torch.tensor([center[tmap[oc], oc] for oc in range(3)])
    tbias = torch.tensor([cb[tmap[oc]] for oc in range(3)])
    return tmap, M, ctap, tbias


def _descale(z, M, ctap, tbias, colour):
    tb = tbias.view(1, 3, 1, 1)
    if colour == "full":
        return torch.einsum("oc,nchw->nohw", torch.linalg.inv(M), (z - tb))
    return (z - tb) / ctap.view(1, 3, 1, 1)


def attack_fixed(i, gdict, colour=None, upsample=None):
    """Color/upsampler-corrected candidates from a gradient dict (real OR synthetic).
    UNCLAMPED (N,3,64,64), conf = |fc1 bias grad|."""
    gd = lib.grads(i)
    C, H, Wd = gd["feature_shape"]
    act = gd["activation"]
    W, b = gdict["fc1.weight"].float(), gdict["fc1.bias"].float()
    feat = (W / b[:, None]).reshape(-1, C, H, Wd)
    tmap, M, ctap, tbias = transmit(i)
    cmode, umode = CONFIG.get(i, DEFAULT)
    cmode = colour if colour is not None else cmode
    umode = upsample if upsample is not None else umode
    z = lib._inv_act(feat[:, tmap, :, :], act)
    rgb = _descale(z, M, ctap, tbias, cmode)
    if (H, Wd) != (64, 64):
        kw = {"align_corners": False} if umode in ("bilinear", "bicubic") else {}
        rgb = F.interpolate(rgb, size=(64, 64), mode=umode, **kw)
    return rgb, b.abs()


def candidates_fixed(i):
    """Real-gradient fixed candidates (drop-in for lib.candidates on 2,3,7)."""
    return attack_fixed(i, lib.grads(i)["gradients"])


def is_downsampled_cnn(i):
    gd = lib.grads(i)
    return gd["family"] == "cnn" and gd["feature_shape"][1] < 64
