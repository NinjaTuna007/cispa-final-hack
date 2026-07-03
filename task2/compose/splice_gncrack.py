"""Splice a G->N candidate block (300,256,256,3) into best_current.npz slots
1500-1799. Writes compose/out/best_gncrack_<tag>.npz and validates format.

Usage:  python compose/splice_gncrack.py <block.npy> <tag>
The block .npy is the local copy of /out/attack_gncrack_<tag>600.npy (pull with
`modal volume get mgi-out attack_gncrack_<tag>600.npy compose/candidates_gn/`).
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
    old = imgs[1500:1800].copy()
    imgs[1500:1800] = blk
    assert imgs.shape == (1800, 256, 256, 3) and imgs.dtype == np.uint8
    assert names[0] == "0000" and names[1500] == "1500" and names[1799] == "1799"
    outp = ROOT / "compose" / "out" / f"best_gncrack_{tag}.npz"
    np.savez_compressed(outp, images=imgs, names=names)
    chk = np.load(outp)
    assert chk["images"].shape == (1800, 256, 256, 3)
    assert (chk["images"][1500:1800] == blk).all()
    assert (chk["images"][:1500] == base["images"][:1500]).all()
    mse_vs_gnB = ((blk.astype(np.int32) - old.astype(np.int32)) ** 2).mean()
    print(f"wrote {outp}")
    print(f"  GN block mean pixel MSE vs current best_current gnB = {mse_vs_gnB:.2f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
