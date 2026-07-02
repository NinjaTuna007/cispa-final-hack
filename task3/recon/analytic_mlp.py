"""
VALIDATED analytic reconstruction for the MLP models (1, 4, 5, 8).

Core identity (single linear layer y = Wx + b, per-example loss L):
    dL/dW[i, :] = (dL/dy_i) * x^T      dL/db[i] = dL/dy_i
  => x_hat_i = dL/dW[i, :] / dL/db[i]
For a *batch*, x_hat_i is the gradient-weighted average of the images that
activate neuron i. Where a neuron is dominated by ONE image (trap weights, or
just a confidently-firing neuron), x_hat_i ≈ that exact image.

Empirically (see task.md): net.0 has 1024 neurons for 128 images, so we get
1024 candidate reconstructions and keep the best 128. |db| is a good confidence
score — high-|db| neurons give crisp faces, the tail gets noisy. Models 1 & 4
(trap weights) reconstruct cleanly; 5 & 8 need the selection step more.

Output: a montage PNG per model + a partial submission dict (models 1,4,5,8)
you can merge into a full 12-model submission. This is a STRONG STARTING POINT,
not a tuned final answer (dedup/clustering + contrast tuning can push it further).

Run:  <venv>/bin/python recon/analytic_mlp.py
Deps: torch, numpy, pillow
"""
import torch, os, math
import numpy as np
from PIL import Image

DATA = os.path.join(os.path.dirname(__file__), "..", "dataset")
OUT = os.path.dirname(__file__)
MLP_MODELS = [1, 4, 5, 8]


def reconstruct(i):
    g = torch.load(os.path.join(DATA, "gradients", f"model{i}.pt"), weights_only=False)["gradients"]
    W, b = g["net.0.weight"].float(), g["net.0.bias"].float()   # (1024,12288), (1024,)
    cand = (W / b[:, None]).reshape(-1, 3, 64, 64)              # 1024 candidates
    order = torch.argsort(b.abs(), descending=True)            # confidence = |db|
    best = cand[order[:128]]                                    # keep 128 most confident
    return best


def save_montage(imgs, path, cols=12):
    n = imgs.shape[0]; rows = math.ceil(n / cols)
    canvas = np.ones((rows * 66, cols * 66, 3), np.uint8) * 255
    for k in range(n):
        im = imgs[k].numpy().transpose(1, 2, 0)
        im = (im - im.min()) / (im.max() - im.min() + 1e-8)     # per-image stretch for VIEWING only
        r, c = divmod(k, cols)
        canvas[r*66:r*66+64, c*66:c*66+64] = (np.clip(im, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(canvas).save(path)


def main():
    submission = {}
    for i in MLP_MODELS:
        best = reconstruct(i)
        submission[f"model{i}"] = best.clamp(0, 1).float()      # SUBMISSION: clamp, do NOT per-image stretch
        save_montage(best, os.path.join(OUT, f"recon_model{i}.png"))
        print(f"model{i}: 128 candidates | raw range [{best.min():.2f},{best.max():.2f}] "
              f"-> saved recon_model{i}.png")
    torch.save(submission, os.path.join(OUT, "partial_submission_mlp.pt"))
    print("saved partial_submission_mlp.pt (models 1,4,5,8 — merge with CNN/ViT recon for full 12)")


if __name__ == "__main__":
    main()
