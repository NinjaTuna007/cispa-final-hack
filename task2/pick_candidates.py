"""
Filter the randomized candidate pool down to one winner per source image.

For each direction, reads generated/<dir>/cand_*.npz (many R candidates per image
+ per-candidate metrics), and per image picks the FLIPPING candidate with the
lowest MSE (best quality). Falls back to the best-scoring non-flipping candidate
if none flipped. Writes generated/<dir>/best.npy (300,256,256,3) uint8 and prints
coverage. This is the "fine-grained selection" step; tweak the rule as needed.

Run:  python pick_candidates.py [--dir nm|mn|gm|gn|all]
"""
import argparse
import glob
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "generated"
DIRS = ["nm", "mn", "gm", "gn"]


def load_dir(d):
    files = sorted(glob.glob(str(OUT / d / "cand_*.npz")),
                   key=lambda p: int(Path(p).stem.split("_")[1]))
    if not files:
        return None
    imgs, met = [], {k: [] for k in ("delta", "la", "lrec", "mse", "flip", "cls")}
    ids = []
    for f in files:
        z = np.load(f)
        imgs.append(z["images"]); ids.append(z["src_ids"])
        for k in met:
            met[k].append(z[k])
    imgs = np.concatenate(imgs)                       # (N, R, H, W, 3)
    met = {k: np.concatenate(v) for k, v in met.items()}
    return imgs, met, np.concatenate(ids)


def pick(d):
    got = load_dir(d)
    if got is None:
        print(f"  {d}: no candidates"); return
    imgs, met, ids = got
    N, R = imgs.shape[:2]
    flip, mse = met["flip"], met["mse"]
    best = np.empty((N, imgs.shape[2], imgs.shape[3], 3), np.uint8)
    picked_flip = np.zeros(N, bool); picked_mse = np.zeros(N)
    for i in range(N):
        cand = np.where(flip[i])[0]
        if len(cand):                                  # flipping candidate, min MSE
            j = cand[np.argmin(mse[i, cand])]; picked_flip[i] = True
        else:                                          # none flipped: best metric proxy
            j = int(np.argmin(mse[i]))
        best[i] = imgs[i, j]; picked_mse[i] = mse[i, j]
    np.save(OUT / d / "best.npy", best)
    cov = picked_flip.mean()
    q = 1 - picked_mse[picked_flip].mean() if picked_flip.any() else float("nan")
    print(f"  {d}: {N} imgs, R={R} | flip-coverage {cov:.1%} | "
          f"mean quality of flippers {q:.4f} -> saved best.npy")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="all")
    args = ap.parse_args()
    for d in (DIRS if args.dir == "all" else [args.dir]):
        pick(d)


if __name__ == "__main__":
    main()
