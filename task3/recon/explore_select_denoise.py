"""STREAM B — selection + denoiser exploration for the analytic models.

Goal: beat the current pipeline (top-128 by |bias_grad| + greedy-cosine dedup,
then per-model TV-chambolle at TV's own optimal strength) on the calibrated
synthetic replica, judged by TRUE Hungarian-matched SSIM.

Fairness rules (see task caveats):
  * Build the synthetic replica ONCE per (model, seed) and reuse the exact same
    (gdict, cand, conf) for every method -> identical inputs, fair delta.
  * The synthetic gradient is cleaner than the real one, so ABSOLUTE SSIM is
    optimistic. Only the DELTA vs the TV baseline (tuned per model) is trusted.
  * Caveat #2: the harness over-rewards smoothing. We tune EACH denoiser to its
    OWN optimal strength and compare denoisers head-to-head at their optima, so
    "wins" cannot be just "more blur".

Run:
  ../.venv/bin/python explore_select_denoise.py            # default model set, 3 seeds
  ../.venv/bin/python explore_select_denoise.py 1 6 --seeds 0 1 2 3 4
  DENOISE=1 ../.venv/bin/python explore_select_denoise.py  # also run denoiser sweep (slow)
"""
import os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from skimage.restoration import (denoise_tv_chambolle, denoise_bilateral,
                                 denoise_wavelet, denoise_nl_means,
                                 estimate_sigma)
from scipy.ndimage import median_filter
import lib, replica

ANALYTIC = [1, 4, 5, 8, 6, 10, 12, 2, 3, 7]
N = int(os.environ.get("N", "64"))   # small scale for CPU; deltas stay informative
FACES = torch.load("celeba64.pt")


# --------------------------------------------------------------------- replica build
def build(i, seed):
    """Reproduce replica.eval_recon's exact synthetic inputs for model i/seed."""
    torch.manual_seed(seed)
    faces = FACES[:N]
    labels = torch.randint(0, 200, (N,))
    gdict, cand, conf = replica.make_synth(i, faces, labels, True, seed + 1)
    return gdict, cand, conf, faces


def score(pred, faces):
    return replica.hungarian_ssim(pred.clamp(0, 1), faces)[0]


# --------------------------------------------------------------------- selections
def sel_top(cand, conf, k=N):
    return cand[conf.argsort(descending=True)[:k]].clamp(0, 1)


def sel_dedup(cand, conf, k=N, thresh=0.95):
    order = conf.argsort(descending=True)
    flat = cand.reshape(cand.shape[0], -1)
    flat = flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-8)
    keep, kept = [], []
    for idx in order.tolist():
        v = flat[idx]
        if kept and (torch.stack(kept) @ v).max().item() > thresh:
            continue
        keep.append(idx); kept.append(v)
        if len(keep) == k:
            break
    if len(keep) < k:
        ks = set(keep)
        for idx in order.tolist():
            if idx not in ks:
                keep.append(idx)
                if len(keep) == k:
                    break
    return cand[torch.tensor(keep[:k])].clamp(0, 1)


def inrange_frac(cand):
    """Per-candidate fraction of pixels already in [0,1] (higher = cleaner)."""
    return ((cand >= 0) & (cand <= 1)).float().mean(dim=(1, 2, 3))


def sel_inrange_pool(cand, conf, k=N, pool=2.0):
    """Take a conf-ranked pool of size pool*k, then keep the k with best inrange."""
    m = min(cand.shape[0], int(pool * k))
    pool_idx = conf.argsort(descending=True)[:m]
    ir = inrange_frac(cand[pool_idx])
    best = pool_idx[ir.argsort(descending=True)[:k]]
    return cand[best].clamp(0, 1)


def sel_combo_score(cand, conf, k=N, alpha=1.0):
    """Rank by conf * (inrange ** alpha)."""
    ir = inrange_frac(cand)
    s = conf * (ir.clamp_min(1e-3) ** alpha)
    return cand[s.argsort(descending=True)[:k]].clamp(0, 1)


def sel_dedup_inrange(cand, conf, k=N, thresh=0.95, pool=2.0):
    """Dedup on a conf-ranked pool, but among near-duplicates keep highest inrange,
    and final fill by inrange rather than raw conf."""
    ir = inrange_frac(cand)
    order = conf.argsort(descending=True)
    flat = cand.reshape(cand.shape[0], -1)
    flat = flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-8)
    keep, kept = [], []
    for idx in order.tolist():
        v = flat[idx]
        if kept and (torch.stack(kept) @ v).max().item() > thresh:
            continue
        keep.append(idx); kept.append(v)
        if len(keep) == k:
            break
    if len(keep) < k:
        ks = set(keep)
        rest = [j for j in range(cand.shape[0]) if j not in ks]
        rest = sorted(rest, key=lambda j: -ir[j].item())
        keep += rest[:k - len(keep)]
    return cand[torch.tensor(keep[:k])].clamp(0, 1)


# --------------------------------------------------------------------- denoisers
def _map(x, fn):
    out = np.stack([fn(im.clamp(0, 1).numpy().transpose(1, 2, 0)) for im in x])
    return torch.from_numpy(out).permute(0, 3, 1, 2).float()


def dn_tv(x, w):
    return _map(x, lambda a: denoise_tv_chambolle(a, weight=w, channel_axis=2))


def dn_bilateral(x, sc):
    return _map(x, lambda a: denoise_bilateral(a, sigma_color=sc, sigma_spatial=2,
                                               channel_axis=2))


def dn_wavelet(x, method="BayesShrink"):
    return _map(x, lambda a: denoise_wavelet(a, channel_axis=2, rescale_sigma=True,
                                             method=method,
                                             mode="soft" if method == "BayesShrink" else "hard"))


def dn_nlm(x, h):
    def f(a):
        sig = np.mean(estimate_sigma(a, channel_axis=2))
        return denoise_nl_means(a, h=h * sig, sigma=sig, fast_mode=True,
                                patch_size=5, patch_distance=6, channel_axis=2)
    return _map(x, f)


def dn_median(x, size):
    return _map(x, lambda a: median_filter(a, size=(size, size, 1)))


def dn_tv_unsharp(x, w, amt):
    """TV denoise then a mild unsharp (adds back structure removed by blur)."""
    d = dn_tv(x, w)
    blur = _gauss(d, 1.0)
    return (d + amt * (d - blur)).clamp(0, 1)


def _gauss(x, s):
    rad = max(1, int(3 * s))
    xs = torch.arange(-rad, rad + 1, dtype=torch.float32)
    k1 = torch.exp(-(xs ** 2) / (2 * s * s)); k1 /= k1.sum()
    k = (k1[:, None] * k1[None, :]).view(1, 1, 2 * rad + 1, 2 * rad + 1).repeat(3, 1, 1, 1)
    return F.conv2d(x, k, padding=rad, groups=3)


# --------------------------------------------------------------------- experiments
def optimal_tv(cand, conf, faces, sel_fn):
    """Best TV over a grid for a given selection, on THIS (cand,conf,faces)."""
    base = sel_fn(cand, conf)
    best_w, best_s = 0.0, score(base, faces)
    for w in (0.2, 0.35, 0.5, 0.7, 0.9):
        s = score(dn_tv(base, w), faces)
        if s > best_s:
            best_w, best_s = w, s
    return best_w, best_s


def run_selection(models, seeds):
    print("\n" + "=" * 78)
    print("SELECTION EXPERIMENT  (each selection scored at ITS OWN optimal TV weight)")
    print("=" * 78)
    sels = {
        "top128":          lambda c, k: sel_top(c, k),
        "dedup.95(base)":  lambda c, k: sel_dedup(c, k, thresh=0.95),
        "dedup.90":        lambda c, k: sel_dedup(c, k, thresh=0.90),
        "dedup.98":        lambda c, k: sel_dedup(c, k, thresh=0.98),
        "inrangePool1.5":  lambda c, k: sel_inrange_pool(c, k, pool=1.5),
        "inrangePool2.5":  lambda c, k: sel_inrange_pool(c, k, pool=2.5),
        "combo^0.5":       lambda c, k: sel_combo_score(c, k, alpha=0.5),
        "combo^1.0":       lambda c, k: sel_combo_score(c, k, alpha=1.0),
        "dedup+inr.95":    lambda c, k: sel_dedup_inrange(c, k, thresh=0.95),
    }
    summary = {}
    for i in models:
        acc = {nm: [] for nm in sels}
        accw = {nm: [] for nm in sels}
        for sd in seeds:
            gdict, cand, conf, faces = build(i, sd)
            for nm, fn in sels.items():
                w, s = optimal_tv(cand, conf, faces, fn)
                acc[nm].append(s); accw[nm].append(w)
        base = np.mean(acc["dedup.95(base)"])
        rows = sorted(((nm, np.mean(v)) for nm, v in acc.items()),
                      key=lambda r: -r[1])
        print(f"\nmodel{i:<2} [{lib.family(i)}] inr={replica.real_inr(i):.3f}  "
              f"baseline(dedup.95)={base:.4f}  seeds={len(seeds)}")
        for nm, mval in rows:
            star = " *BASE" if nm == "dedup.95(base)" else ""
            d = mval - base
            wm = np.mean(accw[nm])
            print(f"   {nm:16} SSIM={mval:.4f}  d={d:+.4f}  tv~{wm:.2f}{star}")
        summary[i] = (base, rows[0])
    print("\n--- selection summary (best per model vs dedup.95 baseline) ---")
    for i, (base, (bnm, bval)) in summary.items():
        print(f"model{i:<2} base={base:.4f} best={bnm} {bval:.4f} d={bval-base:+.4f}")
    return summary


def run_denoise(models, seeds):
    print("\n" + "=" * 78)
    print("DENOISER EXPERIMENT  (fixed selection=dedup.95; each denoiser at its own optimum)")
    print("=" * 78)
    grids = {
        "tv":        (dn_tv, (0.15, 0.25, 0.35, 0.5, 0.65, 0.8, 0.95)),
        "bilateral": (dn_bilateral, (0.05, 0.1, 0.15, 0.2, 0.3)),
        "nlm":       (dn_nlm, (0.6, 0.9, 1.2, 1.6)),
        "median":    (dn_median, (2, 3)),
        "tv+unsharp":(None, None),
        "wav-bayes": (None, None),
        "wav-visu":  (None, None),
    }
    summary = {}
    for i in models:
        per = {nm: [] for nm in grids}
        perp = {nm: [] for nm in grids}
        for sd in seeds:
            gdict, cand, conf, faces = build(i, sd)
            base = sel_dedup(cand, conf, thresh=0.95)
            raw = score(base, faces)
            for nm, (fn, grid) in grids.items():
                if nm == "wav-bayes":
                    s = score(dn_wavelet(base, "BayesShrink"), faces); p = "-"
                elif nm == "wav-visu":
                    s = score(dn_wavelet(base, "VisuShrink"), faces); p = "-"
                elif nm == "tv+unsharp":
                    bp, bs = None, -1
                    for w in (0.35, 0.5, 0.65):
                        for amt in (0.3, 0.6):
                            ss = score(dn_tv_unsharp(base, w, amt), faces)
                            if ss > bs:
                                bs, bp = ss, (w, amt)
                    s, p = bs, bp
                else:
                    bp, bs = None, -1
                    for g in grid:
                        ss = score(fn(base, g), faces)
                        if ss > bs:
                            bs, bp = ss, g
                    s, p = bs, bp
                per[nm].append(s); perp[nm].append(p)
        tvm = np.mean(per["tv"])
        rows = sorted(((nm, np.mean(v)) for nm, v in per.items()), key=lambda r: -r[1])
        print(f"\nmodel{i:<2} [{lib.family(i)}] inr={replica.real_inr(i):.3f}  "
              f"raw(no-dn)={raw:.4f}  TV-baseline={tvm:.4f}  seeds={len(seeds)}")
        for nm, mval in rows:
            star = " *TV" if nm == "tv" else ""
            print(f"   {nm:12} SSIM={mval:.4f}  d_vs_TV={mval-tvm:+.4f}  "
                  f"p={perp[nm][0]}{star}")
        summary[i] = (tvm, rows[0])
    print("\n--- denoiser summary (best per model vs TV) ---")
    for i, (tvm, (bnm, bval)) in summary.items():
        print(f"model{i:<2} TV={tvm:.4f} best={bnm} {bval:.4f} d={bval-tvm:+.4f}")
    return summary


def run_recipe(models, seeds):
    """Combined: baseline (dedup.95 + optimal TV) vs proposed recipe
    (inrange-pool selection + best-of{TV,NLM} at joint optimum). Reports the net
    achievable per-model lift when the two levers are stacked."""
    print("\n" + "=" * 78)
    print("COMBINED RECIPE  (baseline=dedup.95+optTV  vs  inrangePool2.5+best{TV,NLM})")
    print("=" * 78)
    tot_b, tot_r = [], []
    for i in models:
        bs, rs = [], []
        for sd in seeds:
            gdict, cand, conf, faces = build(i, sd)
            base = sel_dedup(cand, conf, thresh=0.95)
            b = max(score(base, faces),
                    max(score(dn_tv(base, w), faces) for w in (0.2, 0.35, 0.5, 0.7, 0.9)))
            rsel = sel_inrange_pool(cand, conf, pool=2.5)
            cands = [score(rsel, faces)]
            cands += [score(dn_tv(rsel, w), faces) for w in (0.2, 0.35, 0.5, 0.7, 0.9)]
            cands += [score(dn_nlm(rsel, h), faces) for h in (0.6, 0.9, 1.2, 1.6)]
            bs.append(b); rs.append(max(cands))
        mb, mr = np.mean(bs), np.mean(rs)
        tot_b.append(mb); tot_r.append(mr)
        print(f"model{i:<2} [{lib.family(i)}] baseline={mb:.4f}  recipe={mr:.4f}  d={mr-mb:+.4f}")
    print(f"\nMEAN over {len(models)} models: baseline={np.mean(tot_b):.4f}  "
          f"recipe={np.mean(tot_r):.4f}  d={np.mean(tot_r)-np.mean(tot_b):+.4f}")


if __name__ == "__main__":
    seeds = [0, 1, 2]
    argv = sys.argv[1:]
    if "--seeds" in argv:
        k = argv.index("--seeds")
        seeds = [int(x) for x in argv[k + 1:] if x.isdigit()]
        argv = argv[:k]                       # models are only before --seeds
    models = [int(x) for x in argv if x.isdigit()] or ANALYTIC
    t0 = time.time()
    if os.environ.get("SELECT", "1") == "1":
        run_selection(models, seeds)
    if os.environ.get("DENOISE", "1") == "1":
        run_denoise(models, seeds)
    if os.environ.get("RECIPE", "0") == "1":
        run_recipe(models, seeds)
    print(f"\n[done in {time.time()-t0:.0f}s]")
