"""
Post-process an existing submission.pt with edge-preserving denoising.

Hypothesis: the analytic reconstructions are structurally correct but carry
high-frequency grain, and SSIM punishes that noise hard (structure term). TV
(total-variation) denoising removes grain while preserving face edges -> should
raise SSIM on the analytic models. The ViT mean-face slots are already smooth,
so we skip them.

Usage:
  .venv/bin/python recon/postprocess.py <in.pt> <out.pt> [weight]   # default weight 0.08
"""
import sys, os
import torch
import numpy as np
from skimage.restoration import denoise_tv_chambolle

IN = sys.argv[1] if len(sys.argv) > 1 else "recon/submission.pt"
OUT = sys.argv[2] if len(sys.argv) > 2 else "recon/submission_dn.pt"
WEIGHT = float(sys.argv[3]) if len(sys.argv) > 3 else 0.08
SKIP = {9, 11}                                   # ViT mean-face already smooth

obj = torch.load(IN, weights_only=False)
out = {}
for i in range(1, 13):
    t = obj[f"model{i}"]
    if i in SKIP:
        out[f"model{i}"] = t.clone()
        continue
    arr = t.numpy().transpose(0, 2, 3, 1)        # (128,64,64,3)
    dn = np.stack([denoise_tv_chambolle(a, weight=WEIGHT, channel_axis=-1) for a in arr])
    out[f"model{i}"] = torch.from_numpy(dn.transpose(0, 3, 1, 2)).float().clamp(0, 1).contiguous()
    # report residual noise removed
    rms = float(((out[f'model{i}'] - t) ** 2).mean() ** 0.5)
    print(f"model{i:<2} denoised (weight={WEIGHT}) rms-change={rms:.4f}")

torch.save(out, OUT)
print(f"\nwrote {OUT}  ({os.path.getsize(OUT)/1e6:.1f} MB)")
