"""Decode the full CelebA (nielsr/CelebA-faces, 202,599 aligned 178x218 imgs) into
64x64 uint8 banks under several candidate preprocessings. One decode pass, K banks.

Cached to datasets/banks/<name>.npy as (N,3,64,64) uint8. These banks are the search
index for the re-identification lookup (see STRATEGY.md)."""
import io, os, glob, time
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

HERE = os.path.dirname(__file__)
SHARDS = sorted(glob.glob(os.path.join(HERE, "datasets/celeba_faces_raw/data/*.parquet")))
OUT = os.path.join(HERE, "datasets/banks")
os.makedirs(OUT, exist_ok=True)
RES = Image.BILINEAR


def crop_c(im, s):
    w, h = im.size
    l, t = (w - s) // 2, (h - s) // 2
    return im.crop((l, t, l + s, t + s))


# candidate transforms: name -> PIL.Image(178x218) -> PIL.Image(64x64)
TRANSFORMS = {
    "crop178":  lambda im: crop_c(im, 178).resize((64, 64), RES),   # square min-dim (team's center_square)
    "resize":   lambda im: im.resize((64, 64), RES),                # direct squash of 178x218
    "crop148":  lambda im: crop_c(im, 148).resize((64, 64), RES),   # tighter face crop (VAE/GAN common)
    "crop128":  lambda im: crop_c(im, 128).resize((64, 64), RES),   # tightest
}


def main(names=None):
    names = names or list(TRANSFORMS)
    banks = {n: np.empty((202599, 3, 64, 64), np.uint8) for n in names}
    i, t0 = 0, time.time()
    for sh in SHARDS:
        pf = pq.ParquetFile(sh)
        for batch in pf.iter_batches(batch_size=1024, columns=["image"]):
            for rec in batch.column("image").to_pylist():
                im = Image.open(io.BytesIO(rec["bytes"])).convert("RGB")
                for n in names:
                    a = np.asarray(TRANSFORMS[n](im), np.uint8).transpose(2, 0, 1)
                    banks[n][i] = a
                i += 1
            if i % 20480 == 0:
                print(f"  {i}/202599  ({time.time()-t0:.0f}s)", flush=True)
    for n in names:
        p = os.path.join(OUT, f"{n}.npy")
        np.save(p, banks[n][:i])
        print("wrote", p, banks[n][:i].shape)
    print(f"done {i} imgs in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    import sys
    main(sys.argv[1:] or None)
