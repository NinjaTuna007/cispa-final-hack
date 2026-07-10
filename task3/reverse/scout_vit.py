"""Scout the ViT lever WITHOUT Modal or oracle calls.

Three probes:
  1. ViT gradient structure (models 9, 11): confirm no per-image-separable layer
     (i.e. analytic truly blocked).
  2. Current ViT floor's offline COVERAGE: hungarian_ssim(floor, held-out CelebA
     batches). This transfers cleanly to real (face->face SSIM, no gradient bias).
  3. A coverage-optimized 128-set (greedy facility location in SSIM space over a
     CelebA pool) vs the current floor and vs random. Is there headroom?

Run: task3/.venv/bin/python reverse/scout_vit.py
"""
import os, sys, math
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "recon"))
sys.path.insert(0, HERE)
import lib  # recon/lib.py

torch.manual_seed(0)


def load_bank(name):
    p = os.path.join(HERE, "facebank", f"{name}.pt")
    d = torch.load(p, weights_only=False)
    if isinstance(d, dict):
        d = d.get("images", d.get("data", next(iter(d.values()))))
    t = torch.as_tensor(d)
    if t.dtype == torch.uint8:
        t = t.float() / 255.0
    return t.float()


def hungarian_ssim(pred, truth):
    S = lib.ssim_matrix(pred, truth).numpy()
    row, col = linear_sum_assignment(-S)
    return S[row, col].mean()


def eval_cover(floor, targets_bank, n_batches=12, bs=128, seed=100):
    """Mean hungarian_ssim of `floor` (128 faces) against random held-out batches."""
    g = torch.Generator().manual_seed(seed)
    N = targets_bank.shape[0]
    vals = []
    for _ in range(n_batches):
        idx = torch.randperm(N, generator=g)[:bs]
        vals.append(hungarian_ssim(floor, targets_bank[idx]))
    return float(np.mean(vals)), float(np.std(vals))


# ---------------------------------------------------------------- probe 1: ViT grad
def probe_vit_structure():
    print("=" * 70)
    print("PROBE 1 — ViT gradient structure (is analytic blocked?)")
    print("=" * 70)
    for i in (9, 11):
        gd = lib.grads(i)
        g = gd["gradients"]
        print(f"\nmodel{i}: family={gd['family']} act={gd['activation']} "
              f"feature_shape={gd.get('feature_shape')} batch={gd.get('batch_size')}")
        for k, v in g.items():
            if v is None:
                continue
            shp = tuple(v.shape)
            # a layer is per-image-separable (trap-attackable) if it's a Linear
            # whose out-dim >= batch_size and takes the raw input/tokens directly
            flag = ""
            if len(shp) == 2 and shp[0] >= 128:
                flag = "  <- Linear out>=128 (candidate trap layer?)"
            print(f"    {k:32s} {shp}{flag}")


# ------------------------------------------------- probe 2+3: floor coverage vs opt
def greedy_facility(pool, val, k=128, chunk_pool=256):
    """Pick k rows of `pool` maximizing sum_v max_{s in S} ssim(s, v).
    Submodular greedy -> (1-1/e) near-optimal. Returns selected indices."""
    P, V = pool.shape[0], val.shape[0]
    # precompute full sim matrix pool x val (P x V)
    print(f"  computing sim matrix {P}x{V} ...", flush=True)
    S = torch.empty(P, V)
    for s in range(0, P, chunk_pool):
        e = min(s + chunk_pool, P)
        S[s:e] = lib.ssim_matrix(pool[s:e], val)
    best = torch.full((V,), -1e9)          # current max sim to selected set, per val
    chosen = []
    for _ in range(k):
        # marginal gain of adding row p = sum_v max(0, S[p] - best)
        gain = torch.clamp(S - best[None, :], min=0).sum(dim=1)
        gain[chosen] = -1e9
        p = int(gain.argmax())
        chosen.append(p)
        best = torch.maximum(best, S[p])
    return chosen


def probe_floor_coverage():
    print("\n" + "=" * 70)
    print("PROBE 2+3 — ViT floor coverage vs coverage-optimized set")
    print("=" * 70)
    sub = torch.load(os.path.join(HERE, "submission_ens.pt"), weights_only=False)
    train = load_bank("train")
    test = load_bank("test")     # held-out target distribution for honest eval
    print(f"facebank train={tuple(train.shape)} test={tuple(test.shape)}")

    # baseline: current floor for each ViT
    for i in (9, 11):
        floor = sub[f"model{i}"].float().clamp(0, 1)
        m, s = eval_cover(floor, test)
        print(f"\nmodel{i}: CURRENT floor coverage(test) = {m:.4f} +/- {s:.4f} "
              f"(mean={floor.mean():.3f} std={floor.std():.3f})")

    # random baseline (128 random train faces)
    ridx = torch.randperm(train.shape[0])[:128]
    m, s = eval_cover(train[ridx], test)
    print(f"\nRANDOM 128 train faces        coverage(test) = {m:.4f} +/- {s:.4f}")

    # coverage-optimized set from a train pool, validated on a DISJOINT train slice
    pool = train[torch.randperm(train.shape[0])[:3000]]
    valsel = train[torch.randperm(train.shape[0])[:1500]]   # selection-time validation
    chosen = greedy_facility(pool, valsel, k=128)
    cover = pool[chosen]
    m, s = eval_cover(cover, test)
    print(f"COVERAGE-OPT 128 (greedy fac) coverage(test) = {m:.4f} +/- {s:.4f} "
          f"(mean={cover.mean():.3f} std={cover.std():.3f})")
    torch.save(cover, os.path.join(HERE, "cover128.pt"))
    print(f"  saved cover128.pt")


if __name__ == "__main__":
    probe_vit_structure()
    probe_floor_coverage()
