"""
Per-block export / assemble for cross-teammate submission merging.

The 1800-slot submission is six fixed 300-image direction blocks:
  0000-0299 M->N   0300-0599 M->G   0600-0899 N->M
  0900-1199 N->G   1200-1499 G->M   1500-1799 G->N

Because best-score-kept is per-team and each direction is scored independently
per image, we can build a submission that takes, per block, whichever teammate's
images are better ("combine the diff"). This tool:
  export   npz -> a folder with per-block .npy (exact) + PNGs (eyeball) + the npz
  assemble per-block .npy from possibly different folders -> a new submission npz

Export:   python blocks.py export --npz submission/submission_delta.npz --out submission/combine/ours [--png]
Assemble: python blocks.py assemble --out submission/combine/merged.npz \
             --base submission/submission_delta.npz \
             --block NtoM=/path/to/teammate/block_NtoM.npy --block GtoM=...
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

# block name -> (start id, src class, dst class)
BLOCKS = [
    ("MtoN", 0), ("MtoG", 300), ("NtoM", 600),
    ("NtoG", 900), ("GtoM", 1200), ("GtoN", 1500),
]
NAMES = np.array([f"{i:04d}" for i in range(1800)])


def export(args):
    d = np.load(args.npz)
    imgs = d["images"]
    assert imgs.shape == (1800, 256, 256, 3) and imgs.dtype == np.uint8
    out = Path(args.out)
    (out / "npy").mkdir(parents=True, exist_ok=True)
    shutil.copy(args.npz, out / "full_submission.npz")

    for name, s in BLOCKS:
        block = imgs[s:s + 300]
        np.save(out / "npy" / f"block_{name}.npy", block)
        if args.png:
            pdir = out / "png" / name
            pdir.mkdir(parents=True, exist_ok=True)
            for j in range(300):
                Image.fromarray(block[j]).save(pdir / f"{s + j:04d}.png")

    readme = out / "README.md"
    readme.write_text(
        "# Per-block export of our winning submission\n\n"
        f"Source: `{Path(args.npz).name}`.\n\n"
        "Block layout (each 300 images):\n\n"
        "| block | ids | our strength |\n|---|---|---|\n"
        "| MtoN | 0000-0299 | STRONG (300/300 flipped, q~0.999) |\n"
        "| MtoG | 0300-0599 | STRONG (~100% ->G, q~0.984) |\n"
        "| NtoM | 0600-0899 | partial (~97/300, q~0.994) |\n"
        "| NtoG | 0900-1199 | STRONG (~100% ->G, q~0.984) |\n"
        "| GtoM | 1200-1499 | UNTAPPED (as-is, scores 0) |\n"
        "| GtoN | 1500-1799 | UNTAPPED (as-is, scores 0) |\n\n"
        "`npy/block_<name>.npy` = (300,256,256,3) uint8, exact submission pixels.\n"
        "`png/<name>/<id>.png` = same images, lossless, for eyeballing.\n\n"
        "To merge: pick the best per-block .npy across teammates and run\n"
        "`python blocks.py assemble --out merged.npz --base full_submission.npz "
        "--block NtoM=<theirs>/block_NtoM.npy ...`\n"
    )
    print(f"exported {args.npz} -> {out}")
    print(f"  per-block npy: {out / 'npy'}" + (f"  + PNGs: {out / 'png'}" if args.png else ""))


def assemble(args):
    base = np.load(args.base)
    out_imgs = base["images"].copy()
    starts = dict((n, s) for n, s in BLOCKS)
    for spec in args.block or []:
        name, path = spec.split("=", 1)
        assert name in starts, f"unknown block {name}; valid: {list(starts)}"
        arr = np.load(path)
        assert arr.shape == (300, 256, 256, 3) and arr.dtype == np.uint8, f"{path}: {arr.shape}"
        out_imgs[starts[name]:starts[name] + 300] = arr
        print(f"  block {name} <- {path}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, images=out_imgs, names=NAMES)
    print(f"assembled -> {args.out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--npz", default="submission/submission_delta.npz")
    e.add_argument("--out", default="submission/combine/ours")
    e.add_argument("--png", action="store_true")
    e.set_defaults(func=export)
    a = sub.add_parser("assemble")
    a.add_argument("--base", default="submission/submission_delta.npz")
    a.add_argument("--out", default="submission/combine/merged.npz")
    a.add_argument("--block", action="append", help="Name=path/to/block_Name.npy")
    a.set_defaults(func=assemble)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
