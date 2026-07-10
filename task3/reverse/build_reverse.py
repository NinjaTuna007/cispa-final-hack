"""Assemble a submission from the learned refiners applied to the REAL gradients.

For each analytic model: real analytic candidates -> select 128 distinct ->
learned refiner (if a checkpoint exists) else TV fallback -> clamp [0,1].
ViTs (9,11): blurry mean-face floor (unchanged; validated best).

  python reverse/build_reverse.py [out_name]         # default submission_reverse.pt
"""
import os, sys, math, json
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
import harness as H
import model as M

CKPT = os.path.join(HERE, "ckpt")
OUT = HERE
ANALYTIC = [1, 4, 5, 8, 6, 10, 12, 2, 7, 3]


def load_refiner(i, dev):
    p = os.path.join(CKPT, f"refiner_model{i}.pt")
    if not os.path.exists(p):
        return None
    d = torch.load(p, map_location="cpu")
    net = M.build("unet", base=d["base"], anchor=d["anchor"],
                  guide_sigma=d["guide_sigma"]).to(dev)
    net.load_state_dict(d["state"]); net.eval()
    return net


@torch.no_grad()
def reconstruct(i, dev):
    cand, conf = H.sanitize(*H.lib.candidates(i))          # REAL candidates, unclamped
    sel, _ = H.select_distinct(cand.clamp(0, 1), conf)     # 128 distinct
    net = load_refiner(i, dev)
    if net is not None:
        out = net(sel.to(dev)).clamp(0, 1).cpu()
        tag = "refiner"
    else:
        # fallback: per-model TV (matches recon/build.py's shipped weights)
        inr = ((cand >= 0) & (cand <= 1)).float().mean().item()
        w = max(0.12, min(0.55, 0.55 - 0.9 * (inr - 0.30)))
        fs = H.lib.grads(i)["feature_shape"]
        if H.lib.family(i) == "cnn" and fs[1] < 64:
            w *= 0.4
        out = H._tv_denoise(sel, min(0.9, w)); tag = f"TV{w:.2f}"
    return out.float().clamp(0, 1), tag


def montage(imgs, path, cols=16):
    n = imgs.shape[0]; rows = math.ceil(n / cols)
    cv = np.ones((rows * 66, cols * 66, 3), np.uint8) * 255
    for k in range(n):
        im = np.clip(imgs[k].numpy().transpose(1, 2, 0), 0, 1)
        r, c = divmod(k, cols); cv[r*66:r*66+64, c*66:c*66+64] = (im * 255).astype(np.uint8)
    Image.fromarray(cv).save(path)


def main():
    out_name = sys.argv[1] if len(sys.argv) > 1 else "submission_reverse.pt"
    dev = H.get_device()
    recon = {}
    for i in ANALYTIC:
        recon[i], tag = reconstruct(i, dev)
        print(f"model{i:<2} [{H.lib.family(i):3}] {tag:10} "
              f"range[{recon[i].min():.2f},{recon[i].max():.2f}] mean {recon[i].mean():.2f}", flush=True)
    # ViT floor: blurry mean face from clean reconstructions
    good = torch.cat([recon[i] for i in (1, 4, 6, 12)], dim=0)
    meanface = good.mean(dim=0, keepdim=True)
    ker = torch.ones(3, 1, 7, 7) / 49.0
    meanface = F.conv2d(meanface, ker, padding=3, groups=3).clamp(0, 1)
    recon[9] = meanface.repeat(128, 1, 1, 1)
    recon[11] = meanface.repeat(128, 1, 1, 1)

    submission = {}
    for i in range(1, 13):
        imgs = recon[i].float().clamp(0, 1).contiguous()
        assert imgs.shape == (128, 3, 64, 64) and torch.isfinite(imgs).all()
        submission[f"model{i}"] = imgs
        montage(imgs, os.path.join(OUT, f"rev_montage_model{i}.png"))
    path = os.path.join(OUT, out_name)
    torch.save(submission, path)
    print(f"\nwrote {path}  ({os.path.getsize(path)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
