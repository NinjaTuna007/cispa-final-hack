"""Splice a G->N candidate block (300,256,256,3) into v9 at slots 1500-1799.
Writes compose/out/v9_<tag>.npz and validates format. Usage:
  python compose/splice_gn_jm.py <block.npy> <tag>
"""
import sys
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V9 = ROOT / "submission" / "submission_v9.npz"


def main(block_path, tag):
    v9 = np.load(V9)
    imgs = v9["images"].copy()
    names = v9["names"]
    blk = np.load(block_path)
    assert blk.shape == (300, 256, 256, 3), blk.shape
    assert blk.dtype == np.uint8, blk.dtype
    imgs[1500:1800] = blk
    assert imgs.shape == (1800, 256, 256, 3) and imgs.dtype == np.uint8
    assert names[0] == "0000" and names[1500] == "1500" and names[1799] == "1799"
    outp = ROOT / "compose" / "out" / f"v9_{tag}.npz"
    np.savez_compressed(outp, images=imgs, names=names)
    # verify roundtrip
    chk = np.load(outp)
    assert chk["images"].shape == (1800, 256, 256, 3)
    assert (chk["images"][1500:1800] == blk).all()
    assert (chk["images"][:1500] == v9["images"][:1500]).all()
    mse = ((blk.astype(np.int32) - v9["images"][1500:1800].astype(np.int32)) ** 2).mean()
    print(f"wrote {outp}  (GN block MSE vs v9 = {mse:.2f})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
