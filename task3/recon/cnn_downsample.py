"""Stream C: downsampled-CNN color + upsampling fix for models 2, 3, 7.

WHY the current recon is pink/magenta + blurry
------------------------------------------------
The conv is a 3x3, 3->8 "trap": output channels 0,1,2 are near-identity
pass-throughs for R,G,B (center tap ~1.03-1.09). lib.candidates_cnn recovers the
feature map, picks those 3 transmit channels, and descales by dividing by the
CENTER TAP only. But each transmit channel also has 8 off-center taps for the
SAME input colour and small cross-channel leakage. In a locally-smooth region the
true gain is the FULL spatial tap sum, not the center tap. Measured per channel:

    model3 effective gain (Mdiag/ctap):  R 1.63x  G 1.06x  B 1.53x
    model7                               R 1.36x  G 1.08x  B 1.31x
    model2                               R 1.19x  G 1.14x  B 1.19x

R and B are boosted far more than G -> R+B without G = MAGENTA/PINK cast (worst on
model 3, then 7; model 2's cast is mild and uniform).

FIX (a) colour: instead of dividing by the center tap, invert the 3x3 colour
matrix  M[out,in] = sum over the 3x3 spatial of the transmit-channel kernels.
   feat_transmit - conv_bias ~= M @ x   ==>   x ~= M^-1 (inv_act(feat) - bias)
This corrects both the per-channel scaling AND the cross-channel leakage.

FIX (b) upsampler: the harness downsamples 64->16/8 with adaptive_avg_pool2d
(box filter). Best inverse upsampler, validated on the synthetic replica:
   16x16 (models 2,7): BICUBIC beats bilinear (~+0.005..0.012 SSIM)
   8x8   (model 3):    BILINEAR beats bicubic (bicubic rings at 8x upscale)

Per-model config below is the winner across the two faithful noise orderings
(colour post-transform on the trusted noise-calibrated candidates, and feat-level
noise injection shared across variants). See _faithC.py / _sweepC.py for the sweep.

Colour full-matrix helps only where the cast is strong (3,7); model 2's mild
uniform cast is better left on the center-tap descale (full-matrix adds noise).

Drop-in: candidates_cnn_fixed(i) returns UNCLAMPED (N,3,64,64) candidates + conf,
same contract as lib.candidates, so build.py can call it for i in {2,3,7}.
"""
import torch
import torch.nn.functional as F
import lib

# (colour_mode, upsampler) per model, validated on the synthetic replica (5 seeds)
CONFIG = {
    2: ("center", "bicubic"),
    3: ("full",   "bilinear"),
    7: ("full",   "bicubic"),
}
DEFAULT = ("full", "bicubic")   # for any other downsampled CNN


def transmit(i):
    """Identify the 3 R/G/B transmit output-channels and the colour operators.
    Returns tmap (list of 3 out-channel idx), M (3x3 spatial-sum colour matrix,
    rows=out R,G,B / cols=in R,G,B), ctap (center taps), tbias (conv bias)."""
    m = lib.state(i)
    cw, cb = m["conv.weight"].float(), m["conv.bias"].float()
    center = cw[:, :, cw.shape[2] // 2, cw.shape[3] // 2]
    tmap = [int(center[:, ic].argmax()) for ic in range(3)]
    M = torch.stack([cw[tmap[oc]].sum(dim=(1, 2)) for oc in range(3)])   # (out,in)
    ctap = torch.tensor([center[tmap[oc], oc] for oc in range(3)])
    tbias = torch.tensor([cb[tmap[oc]] for oc in range(3)])
    return tmap, M, ctap, tbias


def _descale(z, M, ctap, tbias, colour):
    """z = inv_act(feat_transmit); return descaled RGB (N,3,H,W)."""
    tb = tbias.view(1, 3, 1, 1)
    if colour == "full":
        return torch.einsum("oc,nchw->nohw", torch.linalg.inv(M), (z - tb))
    return (z - tb) / ctap.view(1, 3, 1, 1)


def candidates_cnn_fixed(i, colour=None, upsample=None):
    """Colour- and upsampler-corrected analytic candidates for a downsampled CNN.
    UNCLAMPED (N,3,64,64), conf = |fc1 bias grad|. Same contract as lib.candidates.
    Uses the per-model validated CONFIG unless colour/upsample are overridden."""
    gd = lib.grads(i)
    if gd["family"] != "cnn":
        raise ValueError(f"model{i} is {gd['family']}, not cnn")
    C, H, Wd = gd["feature_shape"]
    act = gd["activation"]
    g = gd["gradients"]
    W, b = g["fc1.weight"].float(), g["fc1.bias"].float()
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


def candidates(i, **kw):
    """Family-dispatching drop-in: downsampled CNN -> fixed path, else lib."""
    fam = lib.family(i)
    if fam == "cnn" and lib.grads(i)["feature_shape"][1] < 64:
        return candidates_cnn_fixed(i, **kw)
    return lib.candidates(i, **kw)


if __name__ == "__main__":
    # quick colour-cast report per model
    torch.set_printoptions(precision=3, sci_mode=False)
    for i in (2, 3, 7):
        tmap, M, ctap, tbias = transmit(i)
        gain = torch.diag(M) / ctap
        print(f"model{i} config={CONFIG[i]}  effective gain now (R,G,B)={gain.tolist()}")
