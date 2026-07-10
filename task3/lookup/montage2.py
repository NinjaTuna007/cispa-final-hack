"""Eye-calibrated exactness check, sorted by the RIGHT confidence (cos_margin).

For a model, emit two montages:
  disc_pos_mN.png : positive replica, top-K by cos_margin, triples [recon | NN | TRUE].
                    NN correct (==true source) => we SEE what a genuine hit looks like.
  disc_real_mN.png: real recon, top-K by cos_margin, pairs [recon | NN].
Compare: do the high-margin REAL NNs look as exact as the positive-replica CORRECT NNs?
"""
import os, sys
import numpy as np
import torch
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "recon"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lookup import discriminate as D

HERE = os.path.dirname(__file__)


def img(t):  # (3,64,64) float -> (64,64,3) uint8
    return (t.permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)


def bimg(i):
    return D.BANK[int(i)].transpose(1, 2, 0)


def border(a, color):
    a = a.copy(); a[:2] = color; a[-2:] = color; a[:, :2] = color; a[:, -2:] = color
    return a


def grid(rows, path, per=4):
    blocks = [np.concatenate(rows[k:k+per], 1) for k in range(0, len(rows), per)]
    w = max(b.shape[1] for b in blocks)
    blocks = [np.pad(b, ((0, 0), (0, w-b.shape[1]), (0, 0)), constant_values=255) for b in blocks]
    Image.fromarray(np.concatenate(blocks, 0)).save(path)
    print("->", path)


def main():
    mi = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    K = 16
    gap = np.full((64, 3, 3), 255, np.uint8)
    # positive replica
    recon, true_idx, faces = D.recon_for(mi)
    nn, t1, mg = D.match(recon)
    order = mg.argsort(descending=True)[:K]
    rows = []
    correct = 0
    for p in order.tolist():
        ok = nn[p].item() == true_idx[p].item(); correct += ok
        nnb = border(bimg(nn[p]), [0, 220, 0] if ok else [220, 0, 0])
        rows.append(np.concatenate([img(recon[p]), gap, nnb, gap, bimg(true_idx[p])], 1))
    grid(rows, os.path.join(HERE, f"disc_pos_m{mi}.png"))
    print(f"  positive replica top-{K} by margin: {correct}/{K} NN == true source "
          f"(green=correct). [recon | NN | TRUE]")
    # real
    rr = D.real_recon(mi)
    nn_r, t1_r, mg_r = D.match(rr)
    order = mg_r.argsort(descending=True)[:K]
    rows = [np.concatenate([img(rr[p]), gap, bimg(nn_r[p])], 1) for p in order.tolist()]
    grid(rows, os.path.join(HERE, f"disc_real_m{mi}.png"))
    print(f"  real recon top-{K} by margin: [recon | NN]  (margins "
          f"{mg_r[order][:6].tolist()})")


if __name__ == "__main__":
    main()
