"""Splice a G->M candidate block (300,256,256,3 uint8) into the CURRENT BEST base
(compose/out/best_current.npz) at slots 1200-1499. Writes
compose/out/best_gm_<tag>.npz and validates format. Usage:
  python3 compose/splice_gm_jm.py <block.npy> <tag>
"""
import sys
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "compose" / "out" / "best_current.npz"


def main(block_path, tag):
    base = np.load(BASE)
    imgs = base["images"].copy()
    names = base["names"]
    blk = np.load(block_path)
    assert blk.shape == (300, 256, 256, 3), blk.shape
    assert blk.dtype == np.uint8, blk.dtype
    imgs[1200:1500] = blk
    assert imgs.shape == (1800, 256, 256, 3) and imgs.dtype == np.uint8
    assert names[0] == "0000" and names[1200] == "1200" and names[1499] == "1499" and names[1799] == "1799"
    outp = ROOT / "compose" / "out" / f"best_gm_{tag}.npz"
    np.savez_compressed(outp, images=imgs, names=names)
    chk = np.load(outp)
    assert chk["images"].shape == (1800, 256, 256, 3)
    assert (chk["images"][1200:1500] == blk).all()
    assert (chk["images"][:1200] == base["images"][:1200]).all()
    assert (chk["images"][1500:] == base["images"][1500:]).all()
    mse = ((blk.astype(np.int32) - base["images"][1200:1500].astype(np.int32)) ** 2).mean()
    print(f"wrote {outp}  (GM block px-MSE vs base = {mse:.2f})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
