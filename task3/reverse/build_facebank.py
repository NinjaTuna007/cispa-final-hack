"""Decode CelebA parquet -> a 64x64 face bank (uint8), split train/val/test disjoint.
Center-crop to square (match the existing celeba64 framing) then resize to 64."""
import io, os
import numpy as np
import torch
import pyarrow.parquet as pq
from PIL import Image

HERE = os.path.dirname(__file__)
PARQUET = os.path.join(HERE, "facebank", "_raw", "data", "train-00000-of-00003.parquet")
N_TOTAL = 30000
OUT = os.path.join(HERE, "facebank")


def center_square(im):
    w, h = im.size
    s = min(w, h)
    l, t = (w - s) // 2, (h - s) // 2
    return im.crop((l, t, l + s, t + s))


def main():
    pf = pq.ParquetFile(PARQUET)
    imgs = []
    for batch in pf.iter_batches(batch_size=512, columns=["image"]):
        for rec in batch.column("image").to_pylist():
            im = Image.open(io.BytesIO(rec["bytes"])).convert("RGB")
            im = center_square(im).resize((64, 64), Image.BILINEAR)
            imgs.append(np.asarray(im, dtype=np.uint8))
            if len(imgs) >= N_TOTAL:
                break
        if len(imgs) >= N_TOTAL:
            break
        if len(imgs) % 5120 == 0:
            print(f"  decoded {len(imgs)}/{N_TOTAL}")
    arr = np.stack(imgs).transpose(0, 3, 1, 2)          # (N,3,64,64) uint8
    t = torch.from_numpy(arr)
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(t.shape[0], generator=g)
    t = t[perm]
    train, val, test = t[:26000], t[26000:28000], t[28000:30000]
    torch.save(train, os.path.join(OUT, "train.pt"))
    torch.save(val, os.path.join(OUT, "val.pt"))
    torch.save(test, os.path.join(OUT, "test.pt"))
    print(f"wrote train {tuple(train.shape)}, val {tuple(val.shape)}, test {tuple(test.shape)}")


if __name__ == "__main__":
    main()
