"""Self-contained ViT-attack harness for models 9 & 11.

Imports (read-only) recon/lib.py and recon/vit_attack.py for the verified ViT
forward + SSIM primitives, and adds our own gradient-inversion attack and
floor/lookup evaluation. All offline (replica) — no oracle calls.
"""
import os, sys
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "recon"))
sys.path.insert(0, os.path.join(ROOT, "reverse"))
import lib                       # recon/lib.py
import vit_attack as va          # recon/vit_attack.py  (verified ViT forward)

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# ---------------------------------------------------------------- data
def facebank(split):
    t = torch.load(os.path.join(ROOT, "reverse", "facebank", f"{split}.pt"),
                   weights_only=False)
    return t.float() / 255.0 if t.dtype == torch.uint8 else t.float()


def hungarian_ssim(pred, truth):
    S = lib.ssim_matrix(pred.clamp(0, 1), truth.clamp(0, 1)).numpy()
    row, col = linear_sum_assignment(-S)
    return S[row, col].mean(), S[row, col]


def eval_cover(floor, targets, n_batches=16, bs=128, seed=100):
    """Mean Hungarian SSIM of a fixed 128-set vs random held-out 128-batches.
    This is the honest floor metric (face->face, transfers ~1:1 to real)."""
    g = torch.Generator().manual_seed(seed)
    N = targets.shape[0]
    vals = [hungarian_ssim(floor, targets[torch.randperm(N, generator=g)[:bs]])[0]
            for _ in range(n_batches)]
    return float(np.mean(vals)), float(np.std(vals))
