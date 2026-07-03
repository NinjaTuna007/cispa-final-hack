"""Low-rank (subspace) denoise: the 1024 analytic candidates are linear mixtures
of the SAME 128 true faces, so their signal is rank-128; a robust rank-r
projection strips the small out-of-subspace numerical grain (float32 precision
amplified by the tiny bias-grad) that TV can only blur. Validated to help on BOTH
the faithful (uncalibrated) and calibrated harness.

Robust to ill-conditioned/degenerate candidate matrices (e.g. model3, 8x8 upsample)
via a Gram-matrix eigendecomposition instead of LAPACK SVD.
"""
import numpy as np
import torch


def rank_project(cand, r=128):
    """cand: (N,3,64,64) -> rank-r projected (N,3,64,64). Gram eigh is bulletproof
    where torch.linalg.svd throws on repeated singular values."""
    C = torch.nan_to_num(cand.reshape(cand.shape[0], -1).float())
    r = min(r, C.shape[0] - 1)
    G = C @ C.T                                   # (N,N) symmetric PSD
    G = 0.5 * (G + G.T)
    evals, V = torch.linalg.eigh(G)               # ascending
    Ur = V[:, -r:]                                # top-r left subspace
    proj = Ur @ (Ur.T @ C)
    return proj.reshape(cand.shape).float()
