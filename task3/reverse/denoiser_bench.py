"""Offline denoiser bake-off on the replica (ground truth, zero oracle calls).

For each refined model: run the analytic front-end ONCE (real fwd/bwd -> attack ->
noise-calibrate -> select 128 distinct) to get the same noisy `sel` + `faces`, then
score every candidate denoiser by TRUE Hungarian SSIM. The learned refiner (current
champion) is included as the bar to beat. Also tests refiner->denoise combos.
"""
import os, sys, itertools
import numpy as np
import torch
import torch.nn.functional as F
from skimage.restoration import (denoise_tv_chambolle, denoise_tv_bregman,
                                 denoise_bilateral, denoise_nl_means, denoise_wavelet,
                                 estimate_sigma)
from scipy.ndimage import median_filter

_HERE = os.path.dirname(__file__)
sys.path.insert(0, _HERE)
import harness as H
import model as M

FACES = torch.from_numpy(np.ascontiguousarray(
    torch.load(os.path.join(_HERE, "facebank", "test.pt")).numpy())).float().div(255)  # (2000,3,64,64)
REFINED_MODELS = [1, 4, 5, 6, 8, 10, 12]


# ---- denoiser callables: (B,3,64,64) torch [0,1] -> same ----
def _perimg(x, fn):
    out = np.stack([fn(im.numpy().transpose(1, 2, 0)) for im in x.clamp(0, 1)])
    return torch.from_numpy(out).permute(0, 3, 1, 2).float().clamp(0, 1)


def gaussian(sig):
    k = M._gauss_kernel(sig)[0].repeat(3, 1, 1, 1); r = M._gauss_kernel(sig)[1]
    return lambda x: F.conv2d(x, k, padding=r, groups=3).clamp(0, 1)

def median(sz):     return lambda x: torch.stack([torch.from_numpy(median_filter(im.numpy(), size=(1, sz, sz))) for im in x]).float().clamp(0, 1)
def tvc(w):         return lambda x: _perimg(x, lambda a: denoise_tv_chambolle(a, weight=w, channel_axis=2))
def tvb(w):         return lambda x: _perimg(x, lambda a: denoise_tv_bregman(a, weight=w, channel_axis=2))
def bilat(sc, ss):  return lambda x: _perimg(x, lambda a: denoise_bilateral(a, sigma_color=sc, sigma_spatial=ss, channel_axis=2))
def nlm(h):         return lambda x: _perimg(x, lambda a: denoise_nl_means(a, h=h * estimate_sigma(a, channel_axis=2).mean(), patch_size=5, patch_distance=6, channel_axis=2, fast_mode=True))
def wav(method):    return lambda x: _perimg(x, lambda a: denoise_wavelet(a, method=method, mode="soft", rescale_sigma=True, channel_axis=2))

CANDIDATES = {
    "gauss0.8": gaussian(0.8), "gauss1.2": gaussian(1.2), "gauss1.6": gaussian(1.6),
    "median3": median(3),
    "tvc0.1": tvc(0.1), "tvc0.2": tvc(0.2), "tvc0.35": tvc(0.35), "tvc0.5": tvc(0.5),
    "tvb3": tvb(3.0), "tvb6": tvb(6.0),
    "bilat.1": bilat(0.1, 2), "bilat.2": bilat(0.2, 3),
    "nlm1.0": nlm(1.0), "nlm1.6": nlm(1.6),
    "wav_bayes": wav("BayesShrink"), "wav_visu": wav("VisuShrink"),
}


def load_refiner(i, device):
    ck = os.path.join(_HERE, "ckpt", f"refiner_model{i}.pt")
    if not os.path.isfile(ck):
        return None
    ck = torch.load(ck, map_location=device, weights_only=False)
    net = M.UNetRefiner(base=ck.get("base", 48), anchor=ck.get("anchor", "guide"),
                        guide_sigma=ck.get("guide_sigma", 2.0)).to(device)
    net.load_state_dict(ck["state"]); net.eval()
    return net


def front_end(i, faces, seed=1234):
    g = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, 200, (faces.shape[0],), generator=g)
    gdict = H.replica.synth_gradients(i, faces, labels)
    cand, conf = H.sanitize(*H.attack_dispatch(i, gdict, fixed=False))
    cand = H.replica.match_noise(cand, H.real_inr(i), seed + 1)
    sel, _ = H.select_distinct(cand.clamp(0, 1), conf)
    return sel


def main():
    dev = H.get_device()
    models = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else REFINED_MODELS)]
    faces = FACES[:128]
    hs = lambda p: float(H.hungarian_ssim(p, faces)[0])
    results = {}
    for i in models:
        sel = front_end(i, faces)
        row = {"raw": hs(sel)}
        ref = load_refiner(i, dev)
        if ref is not None:
            with torch.no_grad():
                row["REFINER"] = hs(ref(sel.to(dev)).clamp(0, 1).cpu())
        for name, fn in CANDIDATES.items():
            try:
                row[name] = hs(fn(sel))
            except Exception as e:
                row[name] = float("nan")
        # best classical + refiner->best-classical combo
        classical = {k: v for k, v in row.items() if k not in ("raw", "REFINER")}
        bestc = max(classical, key=classical.get)
        if ref is not None:
            with torch.no_grad():
                refined = ref(sel.to(dev)).clamp(0, 1).cpu()
            row["REF+tvc0.05"] = hs(_tvc_light(refined))
        results[i] = row
        print(f"model{i}: raw={row['raw']:.3f}  REFINER={row.get('REFINER',float('nan')):.3f}  "
              f"best_classical={bestc}={classical[bestc]:.3f}  "
              f"REF+lightTV={row.get('REF+tvc0.05',float('nan')):.3f}")
    # full table
    cols = ["raw", "REFINER"] + list(CANDIDATES) + ["REF+tvc0.05"]
    print("\n" + "model".ljust(7) + "".join(c[:9].rjust(10) for c in cols))
    for i in models:
        print(f"model{i}".ljust(7) + "".join(f"{results[i].get(c,float('nan')):>10.3f}" for c in cols))


def _tvc_light(x):
    return _perimg(x, lambda a: denoise_tv_chambolle(a, weight=0.05, channel_axis=2))


if __name__ == "__main__":
    main()
