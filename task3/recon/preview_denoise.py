"""Preview real denoised reconstructions at several strengths for visual eyeballing."""
import sys, math
import numpy as np, torch
import torch.nn.functional as F
from skimage.restoration import denoise_tv_chambolle
from PIL import Image
import lib


def tv(x, w):
    out = np.stack([denoise_tv_chambolle(im.clamp(0,1).numpy().transpose(1,2,0), weight=w, channel_axis=2) for im in x])
    return torch.from_numpy(out).permute(0,3,1,2).float()


def select_top(cand, conf, k=128):
    return cand[conf.argsort(descending=True)[:k]].clamp(0,1)


def montage(imgs, path, cols=16):
    n=imgs.shape[0]; rows=math.ceil(n/cols)
    cv=np.ones((rows*66, cols*66,3),np.uint8)*255
    for k in range(n):
        im=np.clip(imgs[k].numpy().transpose(1,2,0),0,1)
        r,c=divmod(k,cols); cv[r*66:r*66+64,c*66:c*66+64]=(im*255).astype(np.uint8)
    Image.fromarray(cv).save(path)


if __name__=="__main__":
    i=int(sys.argv[1]); weights=[float(x) for x in sys.argv[2:]] or [0.0,0.2,0.4]
    cand,conf=lib.candidates(i)
    base=select_top(cand,conf)
    for w in weights:
        out = base if w==0 else tv(base,w)
        p=f"/private/tmp/prev_m{i}_tv{w}.png"; montage(out,p); print("wrote",p)
