"""
ConvNeXt-L ImageNet class prediction for the 900 reference images.

The RAR generative argmax class is unreliable for non-members (~37% right), which
caps the N->M attack. A discriminative classifier gives the true visual class for
ALL images -> essential conditioning for N->M (and helps G->M). Same model the
teammate used: convnext_large.fb_in22k_ft_in1k.

Saves generated/clf_top5.npy (900,5) [top-1 = col 0]. CPU is fine (one-off).

Run:  python clf_classes.py            (full 900)
      python clf_classes.py --download (just cache weights, then exit)
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import timm
from PIL import Image

BASE = Path(__file__).resolve().parent
DATA = BASE / "dataset" / "data"
OUT = BASE / "generated"
MODEL = "convnext_large.fb_in22k_ft_in1k"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--batch", type=int, default=50)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {dev}; loading {MODEL} ...", flush=True)
    model = timm.create_model(MODEL, pretrained=True).to(dev).eval()
    if args.download:
        print("weights cached; exiting.")
        return
    cfg = timm.data.resolve_data_config({}, model=model)
    sz = cfg["input_size"][-1]
    mean = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)
    print(f"input size {sz}, mean {cfg['mean']}, std {cfg['std']}", flush=True)

    refs = np.empty((900, 256, 256, 3), np.uint8)
    for i in range(900):
        with Image.open(DATA / f"img_{i:03d}.png") as im:
            refs[i] = np.asarray(im.convert("RGB").resize((256, 256), Image.BILINEAR), np.uint8)

    top5 = np.zeros((900, 5), np.int64)
    with torch.no_grad():
        for i in range(0, 900, args.batch):
            j = min(i + args.batch, 900)
            x = torch.from_numpy(refs[i:j]).float().div(255).permute(0, 3, 1, 2).to(dev)
            x = F.interpolate(x, size=(sz, sz), mode="bicubic", align_corners=False)
            x = (x - mean) / std
            top5[i:j] = model(x).topk(5, dim=1).indices.cpu().numpy()
            print(f"  {j}/900  sample top1 {top5[i, 0]}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "clf_top5.npy", top5)
    print(f"saved {OUT / 'clf_top5.npy'}  (900,5); "
          f"M/N/G top1 samples {top5[0,0]}, {top5[300,0]}, {top5[600,0]}")


if __name__ == "__main__":
    main()
