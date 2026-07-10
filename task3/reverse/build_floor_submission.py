"""Assemble a submission that swaps ONLY the ViT floors (models 9, 11) with an
optimized floor, leaving the 10 analytic models untouched. Base = current best
(submission_ens.pt, 0.4150). Zero-regression: only the 2 ViT slots change.

  task3/.venv/bin/python reverse/build_floor_submission.py \
      --floor reverse/ckpt/learned_floor_<tag>.pt --out reverse/submission_floor.pt

--floor may be a tensor (128,3,64,64) or a dict with key 'faces'. Picks the best
entry of floor_sweep_*.json automatically if --floor is a sweep json.
"""
import os, sys, json, math, argparse
import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "recon"))
import lib


def load_floor(path):
    if path.endswith(".json"):
        rank = json.load(open(path))
        best = rank[0]
        print(f"sweep best: {best['tag']} test={best['test_hssim']:.4f}")
        d = torch.load(best["path"], weights_only=False)
    else:
        d = torch.load(path, weights_only=False)
    faces = d["faces"] if isinstance(d, dict) and "faces" in d else d
    faces = torch.as_tensor(faces).float().clamp(0, 1)
    assert faces.shape == (128, 3, 64, 64), faces.shape
    assert torch.isfinite(faces).all()
    return faces


def montage(imgs, path, cols=16):
    n = imgs.shape[0]; rows = math.ceil(n / cols)
    cv = np.ones((rows * 66, cols * 66, 3), np.uint8) * 255
    for k in range(n):
        im = np.clip(imgs[k].numpy().transpose(1, 2, 0), 0, 1)
        r, c = divmod(k, cols); cv[r*66:r*66+64, c*66:c*66+64] = (im * 255).astype(np.uint8)
    Image.fromarray(cv).save(path)


def hungarian_ssim_vs(faces, targets, n_batches=16, seed=100):
    from scipy.optimize import linear_sum_assignment
    g = torch.Generator().manual_seed(seed)
    N = targets.shape[0]; vals = []
    for _ in range(n_batches):
        idx = torch.randperm(N, generator=g)[:128]
        S = lib.ssim_matrix(faces, targets[idx]).numpy()
        r, c = linear_sum_assignment(-S); vals.append(S[r, c].mean())
    return float(np.mean(vals)), float(np.std(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--floor", required=True)
    ap.add_argument("--base", default=os.path.join(HERE, "submission_ens.pt"))
    ap.add_argument("--out", default=os.path.join(HERE, "submission_floor.pt"))
    ap.add_argument("--models", default="9,11")
    args = ap.parse_args()

    faces = load_floor(args.floor)
    sub = torch.load(args.base, weights_only=False)

    # honest sanity vs held-out val + test banks (a 3rd split for val)
    def bank(name):
        d = torch.load(os.path.join(HERE, "facebank", f"{name}.pt"), weights_only=False)
        t = torch.as_tensor(d); return t.float() / 255 if t.dtype == torch.uint8 else t.float()
    for nm in ("val", "test"):
        m, s = hungarian_ssim_vs(faces, bank(nm))
        print(f"floor vs {nm}: E[HSSIM]={m:.4f} +/- {s:.4f}")

    for mi in [int(x) for x in args.models.split(",")]:
        old = sub[f"model{mi}"].float()
        mo, so = hungarian_ssim_vs(old, bank("test"))
        sub[f"model{mi}"] = faces.clone()
        print(f"model{mi}: old floor test={mo:.4f} -> new floor  (mean {faces.mean():.3f} std {faces.std():.3f})")
        montage(faces, os.path.join(HERE, f"floor_montage_model{mi}.png"))

    # integrity
    for mi in range(1, 13):
        t = sub[f"model{mi}"]
        assert tuple(t.shape) == (128, 3, 64, 64) and torch.isfinite(t).all(), mi
        sub[f"model{mi}"] = t.float().clamp(0, 1).contiguous()
    torch.save(sub, args.out)
    print(f"\nwrote {args.out}  ({os.path.getsize(args.out)/1e6:.1f} MB)")
    print(f"montages: floor_montage_model9.png / _model11.png  — INSPECT before submitting")


if __name__ == "__main__":
    main()
