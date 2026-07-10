"""Identify the organizers' 178->64 downsample filter.

The analytic recon of a confident-match slot IS the true private image + noise. The true
private image = matched CelebA original processed by the ORGANIZERS' resize filter. So
across candidate filters F, mean SSIM(recon, celeba_j^F) is maximised at F = theirs
(the noise is filter-independent, so the ranking is informative). Rebuilding the bank
with the winning filter pushes correct swaps from ~0.85 toward ~1.0.
"""
import os, sys, io, glob
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import pyarrow.parquet as pq
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "recon"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from recon import lib
from lookup import discriminate as D
from lookup.build_swap import gate

SHARDS = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "datasets/celeba_faces_raw/data/*.parquet")))
_ROWS = 67533  # rows per shard (verified)


def natives(idxs):
    """Decode a set of bank indices -> {j: native 178x218 PIL}, one pass per shard."""
    out = {}
    by_shard = {}
    for j in idxs:
        by_shard.setdefault(j // _ROWS, []).append(j)
    for sh_i, js in by_shard.items():
        want = {j % _ROWS: j for j in js}
        pf = pq.ParquetFile(SHARDS[sh_i]); seen = 0
        for b in pf.iter_batches(batch_size=4096, columns=["image"]):
            n = b.num_rows
            hit = [r for r in want if seen <= r < seen + n]
            if hit:
                recs = b.column("image").to_pylist()
                for r in hit:
                    out[want[r]] = Image.open(io.BytesIO(recs[r - seen]["bytes"])).convert("RGB")
            seen += n
            if len(out) == len(idxs):
                break
    return out


def crop178(im):
    w, h = im.size; s = 178
    l, t = (w - s) // 2, (h - s) // 2
    return im.crop((l, t, l + s, t + s))


def to64_pil(im, flt):
    return torch.from_numpy(np.asarray(crop178(im).resize((64, 64), flt), np.float32)
                            .transpose(2, 0, 1) / 255.)


def to64_torch(im, mode, aa):
    x = torch.from_numpy(np.asarray(crop178(im), np.float32).transpose(2, 0, 1) / 255.)[None]
    y = F.interpolate(x, size=(64, 64), mode=mode, antialias=aa) if mode != "area" \
        else F.interpolate(x, size=(64, 64), mode="area")
    return y[0]


METHODS = {
    "pil_bilinear": lambda im: to64_pil(im, Image.BILINEAR),
    "pil_bicubic":  lambda im: to64_pil(im, Image.BICUBIC),
    "pil_lanczos":  lambda im: to64_pil(im, Image.LANCZOS),
    "pil_box":      lambda im: to64_pil(im, Image.BOX),
    "pil_hamming":  lambda im: to64_pil(im, Image.HAMMING),
    "pil_nearest":  lambda im: to64_pil(im, Image.NEAREST),
    "tv_bilinear_aa":  lambda im: to64_torch(im, "bilinear", True),
    "tv_bilinear_noaa":lambda im: to64_torch(im, "bilinear", False),
    "tv_bicubic_aa":   lambda im: to64_torch(im, "bicubic", True),
    "tv_area":         lambda im: to64_torch(im, "area", False),
}


def main():
    models = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["4"])]
    tau = float(sys.argv[2]) if len(sys.argv) > 2 else 0.12
    for i in models:
        q = D.real_recon(i)
        nn, t1, mg = D.match(q)
        ch = gate(nn, mg, tau)[:60]                        # top confident matches
        print(f"\nmodel{i}: {len(ch)} confident slots (tau={tau}); mean SSIM(recon, celeba^F):")
        # decode each matched native once, then apply all methods
        recons = torch.stack([q[p] for p, _ in ch])
        ims = natives([j for _, j in ch])
        variants = {m: [] for m in METHODS}
        for (p, j) in ch:
            im = ims[j]
            for m, fn in METHODS.items():
                variants[m].append(fn(im))
        for m in METHODS:
            V = torch.stack(variants[m])
            s = torch.stack([lib.ssim_matrix(recons[k:k+1], V[k:k+1])[0, 0] for k in range(len(ch))])
            print(f"  {m:<18} {s.mean():.4f}")


if __name__ == "__main__":
    main()
