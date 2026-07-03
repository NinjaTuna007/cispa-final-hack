"""Find the per-model calibrated-synthetic-optimal TV denoise weight for each
analytic model, averaged over seeds. Prints a weight table for build.py."""
import numpy as np, torch
from skimage.restoration import denoise_tv_chambolle
import replica, lib

GRID = [0.15, 0.25, 0.35, 0.5, 0.65, 0.8, 0.95, 1.1]
SEEDS = [0, 1, 2]


def tv_fn(w):
    def f(cand, conf, gdict, faces, i):
        sel = cand[conf.argsort(descending=True)[:128]].clamp(0, 1)
        if w <= 0:
            return sel
        out = np.stack([denoise_tv_chambolle(im.numpy().transpose(1, 2, 0), weight=w, channel_axis=2) for im in sel])
        return torch.from_numpy(out).permute(0, 3, 1, 2).float()
    return f


if __name__ == "__main__":
    analytic = [i for i in range(1, 13) if lib.family(i) != "vit"]
    best = {}
    for i in analytic:
        scores = []
        for w in GRID:
            s = np.mean([replica.eval_recon(i, tv_fn(w), seed=sd) for sd in SEEDS])
            scores.append(s)
        bi = int(np.argmax(scores))
        best[i] = GRID[bi]
        print(f"model{i:<2} inr={replica.real_inr(i):.3f} opt_tv={GRID[bi]:.2f} "
              f"ssim={scores[bi]:.4f}  | " + " ".join(f"{w}:{s:.3f}" for w, s in zip(GRID, scores)))
    print("\nWEIGHTS =", {i: best[i] for i in analytic})
