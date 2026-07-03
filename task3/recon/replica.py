"""Synthetic-replica calibration harness.

We have NO ground truth for the real private images, so we build a faithful
replica: take the REAL model weights, run a genuine forward+backward on a batch
of KNOWN faces, then run our analytic attack + postprocessing on those synthetic
gradients and measure TRUE SSIM (Hungarian-matched, like the grader). This lets
us tune denoise/selection/optimization offline against real SSIM instead of
burning 1-per-5-min oracle submissions.

Validity check built in: the synthetic recon's noise character (frac-in-range,
high-freq energy) should resemble the real recon's — printed for comparison.
"""
import sys
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
import lib

ACT = {"relu": F.relu, "sigmoid": torch.sigmoid, "tanh": torch.tanh,
       "gelu": F.gelu}


def forward_mlp(x, sd, act):
    a = ACT[act]
    x = x.reshape(x.shape[0], -1)
    x = a(F.linear(x, sd["net.0.weight"], sd["net.0.bias"]))
    x = a(F.linear(x, sd["net.2.weight"], sd["net.2.bias"]))
    return F.linear(x, sd["net.5.weight"], sd["net.5.bias"])


def forward_cnn(x, sd, act, feat_shape):
    a = ACT[act]
    C, H, Wd = feat_shape
    x = a(F.conv2d(x, sd["conv.weight"], sd["conv.bias"], padding=1))
    if (H, Wd) != (x.shape[2], x.shape[3]):
        x = F.adaptive_avg_pool2d(x, (H, Wd))       # replicate downsample
    x = x.reshape(x.shape[0], -1)
    x = a(F.linear(x, sd["fc1.weight"], sd["fc1.bias"]))
    return F.linear(x, sd["head.weight"], sd["head.bias"])


def synth_gradients(i, faces, labels):
    """Run a real forward+backward with model i's weights on `faces`; return a
    gradient dict shaped like the real gradient files."""
    gd = lib.grads(i)
    fam, act, fs = gd["family"], gd["activation"], gd["feature_shape"]
    sd = {k: v.float().clone().requires_grad_(True) for k, v in lib.state(i).items()}
    if fam == "mlp":
        logits = forward_mlp(faces, sd, act)
    elif fam == "cnn":
        logits = forward_cnn(faces, sd, act, fs)
    else:
        raise ValueError(fam)
    loss = F.cross_entropy(logits, labels)
    grads = torch.autograd.grad(loss, [sd[k] for k in sd], allow_unused=True)
    return {k: (g.detach() if g is not None else None) for k, g in zip(sd, grads)}


# ------- attack the synthetic gradients (mirror lib.candidates but on our grads) -----
def attack(i, gdict):
    gd = lib.grads(i)
    fam, act, fs = gd["family"], gd["activation"], gd["feature_shape"]
    if fam == "mlp":
        W, b = gdict["net.0.weight"], gdict["net.0.bias"]
        cand = (W / b[:, None]).reshape(-1, 3, 64, 64)
        return cand, b.abs()
    C, H, Wd = fs
    W, b = gdict["fc1.weight"], gdict["fc1.bias"]
    feat = (W / b[:, None]).reshape(-1, C, H, Wd)
    m = lib.state(i)
    cw, cb = m["conv.weight"].float(), m["conv.bias"].float()
    kh, kw = cw.shape[2] // 2, cw.shape[3] // 2
    center = cw[:, :, kh, kw]
    tmap = [int(center[:, ic].argmax()) for ic in range(3)]
    taps = torch.tensor([center[tmap[ic], ic] for ic in range(3)]).view(1, 3, 1, 1)
    tbias = torch.tensor([cb[tmap[ic]] for ic in range(3)]).view(1, 3, 1, 1)
    rgb = feat[:, tmap, :, :]
    rgb = (lib._inv_act(rgb, act) - tbias) / taps
    if (H, Wd) != (64, 64):
        rgb = F.interpolate(rgb, size=(64, 64), mode="bilinear", align_corners=False)
    return rgb, b.abs()


def hungarian_ssim(pred, truth):
    """pred,truth: (P,3,64,64),(T,3,64,64) in [0,1]. Grader-style: max-total-SSIM
    one-to-one match, mean over matched. Returns (mean_ssim, matched_ssims)."""
    S = lib.ssim_matrix(pred, truth).numpy()
    row, col = linear_sum_assignment(-S)
    matched = S[row, col]
    return matched.mean(), matched


def match_noise(cand, real_inr, seed=1):
    """Inject heavy-tailed noise into synthetic candidates until their in-[0,1]
    fraction matches the real candidates' (real is noisier than the clean
    synthetic). Makes the synthetic a faithful proxy for tuning denoise."""
    cur = ((cand >= 0) & (cand <= 1)).float().mean().item()
    if cur <= real_inr:
        return cand
    torch.manual_seed(seed)
    base = torch.randn_like(cand)
    lo, hi, a = 0.0, 3.0, 1.0
    for _ in range(24):
        a = (lo + hi) / 2
        n = ((cand + a * base >= 0) & (cand + a * base <= 1)).float().mean().item()
        lo, hi = (a, hi) if n > real_inr else (lo, a)
    return cand + a * base


def real_inr(i):
    c = lib.candidates(i)[0]
    return ((c >= 0) & (c <= 1)).float().mean().item()


def make_synth(i, faces, labels, calibrate=True, seed=1):
    """Return (gdict, cand, conf) for the synthetic replica of model i.
    gdict = full synthetic gradient (for optimization methods); cand/conf =
    analytic candidates (noise-matched to real if calibrate)."""
    gdict = synth_gradients(i, faces, labels)
    cand, conf = attack(i, gdict)
    if calibrate:
        cand = match_noise(cand, real_inr(i), seed)
    return gdict, cand, conf


def eval_recon(i, produce_fn, faces=None, n=128, calibrate=True, seed=0):
    """Measure TRUE Hungarian-matched SSIM of a reconstruction method on the
    synthetic replica. `produce_fn(cand, conf, gdict, faces, i) -> (n,3,64,64)`
    in [0,1]. `faces` are the known ground-truth inputs. calibrate=True matches
    the candidate noise to the real gradients (faithful; the synthetic GRADIENT
    is still cleaner than real, so optimization results are an upper bound —
    judge them RELATIVE to analytic+denoise, not in absolute)."""
    torch.manual_seed(seed)
    faces = (faces if faces is not None else torch.load("celeba64.pt"))[:n]
    labels = torch.randint(0, 200, (n,))
    gdict, cand, conf = make_synth(i, faces, labels, calibrate, seed + 1)
    pred = produce_fn(cand, conf, gdict, faces, i).clamp(0, 1)
    return hungarian_ssim(pred, faces)[0]


if __name__ == "__main__":
    torch.manual_seed(0)
    faces_all = torch.load("recon/celeba64.pt")
    models = [int(x) for x in sys.argv[1:]] or [1, 4, 5, 8, 6, 10, 12]
    for i in models:
        faces = faces_all[:128]
        labels = torch.randint(0, 200, (128,))
        gdict = synth_gradients(i, faces, labels)
        cand, conf = attack(i, gdict)
        # simple selection: top-128 by conf, clamp
        order = conf.argsort(descending=True)[:128]
        pred = cand[order].clamp(0, 1)
        inr = ((cand >= 0) & (cand <= 1)).float().mean().item()
        m, matched = hungarian_ssim(pred, faces)
        print(f"model{i:<2} [{lib.grads(i)['family']}] synthetic attack: "
              f"SSIM(top128)={m:.4f}  cand-inrange={inr:.2f}  "
              f"matched[min={matched.min():.2f},med={np.median(matched):.2f},max={matched.max():.2f}]")
