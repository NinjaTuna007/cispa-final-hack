"""Reference: analytic + #39 per-model TV weights, measured on the calibrated
synthetic harness. Used to verify workflow-agent claims and spot headroom."""
import numpy as np, torch
from skimage.restoration import denoise_tv_chambolle
import replica, lib

# #39 per-model TV weights (STRENGTH=1.0 formula)
W39 = {1: .36, 4: .38, 5: .46, 8: .51, 6: .53, 10: .31, 12: .18, 2: .07, 3: .12, 7: .10}
SEEDS = [0, 1, 2]


def tv_fn(w):
    def f(cand, conf, gdict, faces, i):
        sel = cand[conf.argsort(descending=True)[:128]].clamp(0, 1)
        out = np.stack([denoise_tv_chambolle(im.numpy().transpose(1, 2, 0), weight=w, channel_axis=2) for im in sel])
        return torch.from_numpy(out).permute(0, 3, 1, 2).float()
    return f


def raw_fn(cand, conf, gdict, faces, i):
    return cand[conf.argsort(descending=True)[:128]].clamp(0, 1)


if __name__ == "__main__":
    tot_raw, tot_tv = [], []
    for i in sorted(W39):
        r = np.mean([replica.eval_recon(i, raw_fn, seed=s) for s in SEEDS])
        t = np.mean([replica.eval_recon(i, tv_fn(W39[i]), seed=s) for s in SEEDS])
        tot_raw.append(r); tot_tv.append(t)
        print(f"model{i:<2} raw={r:.4f}  +TV({W39[i]})={t:.4f}  gain={t-r:+.4f}", flush=True)
    print(f"\nMEAN analytic-models: raw={np.mean(tot_raw):.4f}  +TV={np.mean(tot_tv):.4f}  (calibrated synthetic; optimistic vs real)")
