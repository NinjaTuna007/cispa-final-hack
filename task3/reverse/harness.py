"""Learned-refiner harness for Task 3.

Reuses the validated analytic attack (recon/lib, recon/replica) as an exact
front-end, then trains a per-model network to clean the noisy reconstruction.
Everything is measured with TRUE Hungarian-matched SSIM on HELD-OUT faces so the
offline number faithfully predicts the leaderboard.

Pipeline mirrored from inference:
  faces --(real fwd/bwd through model i)--> gradient
        --(analytic attack: dW/db, conv-inversion)--> ~1024 noisy candidates
        --(calibrate noise to the REAL gradient's severity)--> noisy candidates
        --(select 128 distinct by confidence)--> 128 recons
        --(REFINER)--> 128 clean faces  -> Hungarian SSIM vs the 128 true faces
"""
import os, sys
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "..", "recon"))
import lib          # noqa: E402  (recon/lib.py)
import replica      # noqa: E402  (recon/replica.py)
import cnn_fix      # noqa: E402  (reverse/cnn_fix.py — color/upsampler-fixed front-end for 2,3,7)


def attack_dispatch(i, gdict, fixed=False):
    """Analytic attack on a gradient dict. If fixed and model is a downsampled CNN
    (2,3,7), use the color-matrix + best-upsampler front-end; else the standard one."""
    if fixed and cnn_fix.is_downsampled_cnn(i):
        return cnn_fix.attack_fixed(i, gdict)
    return replica.attack(i, gdict)


# --------------------------------------------------------------------- device
def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# --------------------------------------------------------- differentiable SSIM
def _gauss_kernel(win=11, sigma=1.5):
    xs = torch.arange(win, dtype=torch.float32) - (win - 1) / 2
    g = torch.exp(-(xs ** 2) / (2 * sigma * sigma)); g /= g.sum()
    return (g[:, None] * g[None, :]).view(1, 1, win, win)


_SSIM_K = _gauss_kernel()
_C1, _C2 = 0.01 ** 2, 0.03 ** 2


def ssim_per_image(pred, target, kernel=None):
    """Differentiable canonical MSSIM per image. pred,target: (B,3,64,64) in [0,1].
    Matches recon/lib.ssim_matrix (11x11 gaussian sigma 1.5, valid conv, per-channel
    mean, data_range=1). Returns (B,) SSIM in [-1,1]."""
    k = (kernel if kernel is not None else _SSIM_K).to(pred.device)
    k = k.repeat(pred.shape[1], 1, 1, 1)
    g = pred.shape[1]
    mp = F.conv2d(pred, k, groups=g)
    mt = F.conv2d(target, k, groups=g)
    mp2, mt2, mpt = mp * mp, mt * mt, mp * mt
    sp = F.conv2d(pred * pred, k, groups=g) - mp2
    st = F.conv2d(target * target, k, groups=g) - mt2
    spt = F.conv2d(pred * target, k, groups=g) - mpt
    num = (2 * mpt + _C1) * (2 * spt + _C2)
    den = (mp2 + mt2 + _C1) * (sp + st + _C2)
    return (num / den).mean(dim=(1, 2, 3))


def ssim_loss(pred, target, l1=0.15):
    """1 - SSIM + l1 * L1. Both terms in [0,1]-ish; SSIM drives structure."""
    s = ssim_per_image(pred, target).mean()
    return (1.0 - s) + l1 * F.l1_loss(pred, target)


# ------------------------------------------------------ analytic front-end
def analytic_candidates(i, gdict):
    """Run the analytic attack on a (synthetic or real) gradient dict for model i,
    returning (cand (N,3,64,64) UNCLAMPED, conf (N,)). Mirrors replica.attack."""
    return replica.attack(i, gdict)


def real_inr(i):
    return replica.real_inr(i)


def sanitize(cand, conf):
    """Drop non-finite candidates (neurons with ~0 bias-grad -> Inf/NaN on division).
    Their confidence |db| is ~0 so they'd never be selected anyway; on REAL gradients
    (all bias-grads nonzero) this is a no-op, so train/inference stay consistent."""
    finite = torch.isfinite(cand).reshape(cand.shape[0], -1).all(dim=1)
    if finite.all():
        return cand, conf
    return cand[finite], conf[finite]


def calibrate_noise(cand, target_inr, seed):
    return replica.match_noise(cand, target_inr, seed)


def select_distinct(cand, conf, k=128, thresh=0.95):
    """Greedy confidence-ordered cosine dedup -> k distinct candidates. Mirrors
    recon/build.select_distinct exactly (so eval matches the shipped pipeline)."""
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
    return cand[torch.tensor(keep[:k])], torch.tensor(keep[:k])


def hungarian_ssim(pred, truth):
    return replica.hungarian_ssim(pred, truth)


# ------------------------------------------------------ training-pair generation
def best_candidate_per_face(cand, faces):
    """For each face, the analytic candidate that best reconstructs it (nearest in
    pixel L2 on clamped candidates). cand:(N,3,64,64), faces:(B,3,64,64).
    Returns idx (B,) into cand. The analytic recon of image k is literally image k
    plus noise, so its L2-nearest candidate is the correct correspondence."""
    c = cand.clamp(0, 1).reshape(cand.shape[0], -1)
    f = faces.reshape(faces.shape[0], -1)
    # ||c - f||^2 = ||c||^2 + ||f||^2 - 2 c·f ; argmin over candidates per face
    d = (c * c).sum(1)[:, None] - 2 * (c @ f.t())     # (N,B) up to +||f||^2 (const per face)
    return d.argmin(dim=0)                             # (B,)


def gen_batch(i, faces128, labels=None, seed=0, fixed=False):
    """One client batch: real fwd/bwd -> analytic candidates -> best-per-face pairs.
    Returns (best_cand (128,3,64,64) clamped [0,1] WITH real leakage noise,
             faces (128,3,64,64) targets, conf-of-best (128,))."""
    B = faces128.shape[0]
    if labels is None:
        g = torch.Generator().manual_seed(seed)
        labels = torch.randint(0, 200, (B,), generator=g)
    gdict = replica.synth_gradients(i, faces128, labels)
    cand, conf = sanitize(*attack_dispatch(i, gdict, fixed))
    idx = best_candidate_per_face(cand, faces128)
    return cand[idx].clamp(0, 1), faces128, conf[idx]


def build_pair_pool(i, faces, batch=128, seed=0, log=print):
    """Run gen_batch over the whole face set (in 128-image client batches) and
    stack all (noisy_cand, target) pairs. faces:(M,3,64,64)."""
    ins, tgts = [], []
    M = faces.shape[0]
    nb = M // batch
    for b in range(nb):
        fb = faces[b * batch:(b + 1) * batch]
        bc, tg, _ = gen_batch(i, fb, seed=seed + b)
        ins.append(bc); tgts.append(tg)
        if log and (b + 1) % 20 == 0:
            log(f"  model{i}: pair pool {(b + 1) * batch}/{nb * batch}")
    return torch.cat(ins), torch.cat(tgts)


# ------------------------------------------------------------------ evaluation
def _tv_denoise(x, w):
    from skimage.restoration import denoise_tv_chambolle
    if w <= 0:
        return x.clamp(0, 1)
    out = np.stack([denoise_tv_chambolle(im.clamp(0, 1).numpy().transpose(1, 2, 0),
                                         weight=w, channel_axis=2) for im in x])
    return torch.from_numpy(out).permute(0, 3, 1, 2).float().clamp(0, 1)


def eval_pipeline(i, faces_val, refiner=None, device="cpu", tv_weight=None,
                  target_inr=None, seed=1234, batch=128, fixed=False):
    """Honest held-out eval mirroring inference. faces_val:(128,3,64,64).
    Returns dict with raw / (tv or refined) Hungarian SSIM on the SAME selection.
    Note: synth_gradients needs autograd, so this is NOT wrapped in no_grad; only
    the refiner forward is."""
    g = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, 200, (faces_val.shape[0],), generator=g)
    gdict = replica.synth_gradients(i, faces_val, labels)
    cand, conf = sanitize(*attack_dispatch(i, gdict, fixed))
    if target_inr is None:
        target_inr = real_inr(i)
    cand = replica.match_noise(cand, target_inr, seed + 1)
    sel, _ = select_distinct(cand.clamp(0, 1), conf)
    out = {"raw": hungarian_ssim(sel, faces_val)[0]}
    if tv_weight is not None:
        out["tv"] = hungarian_ssim(_tv_denoise(sel, tv_weight), faces_val)[0]
    if refiner is not None:
        refiner.eval()
        with torch.no_grad():
            ref = refiner(sel.to(device)).clamp(0, 1).cpu()
        out["refined"] = hungarian_ssim(ref, faces_val)[0]
    return out
