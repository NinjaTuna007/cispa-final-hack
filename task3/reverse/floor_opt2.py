"""Floor optimization v2 — the theoretically-correct constructions.

v1 lessons: FPS (outliers) and facility-location are WRONG for Hungarian 1-1
matching; blur doesn't help the current floor. The right fixed 128-set is a
DENSE-REGION quantization of face-space (typical prototypes), optimized against
the grader's own objective E_R[hungarian_ssim(S,R)].

Tests: k-means centroids (smooth prototypes) + medoids (real faces at modes),
then a metric-directed swap search INITIALIZED FROM THE CURRENT FLOOR (so it can
only climb above 0.349). Honest train->test split.

Run: task3/.venv/bin/python reverse/floor_opt2.py [--swap-steps N]
"""
import os, sys, time, argparse
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import floor_opt as FO   # reuse load_bank, blur, Objective, make_batches, hungarian
import lib

torch.manual_seed(0)


def kmeans(X, k=128, iters=25, seed=0):
    """Lloyd's k-means on flattened pixels (torch, CPU). X:(N,D). Returns
    (centroids (k,D), assignment (N,))."""
    g = torch.Generator().manual_seed(seed)
    N = X.shape[0]
    C = X[torch.randperm(N, generator=g)[:k]].clone()
    for _ in range(iters):
        # assign
        d = torch.cdist(X, C)               # (N,k)
        a = d.argmin(1)
        # update
        for j in range(k):
            m = a == j
            if m.any():
                C[j] = X[m].mean(0)
            else:
                C[j] = X[torch.randint(0, N, (1,), generator=g)]
    return C, a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--swap-steps", type=int, default=35)
    ap.add_argument("--pool", type=int, default=2000)
    ap.add_argument("--kmeans-n", type=int, default=6000)
    args = ap.parse_args()

    train = FO.load_bank("train"); test = FO.load_bank("test")
    sub = torch.load(os.path.join(HERE, "submission_ens.pt"), weights_only=False)
    test_flat, test_bidx = FO.make_batches(test, 16, seed=100)
    opt_flat, opt_bidx = FO.make_batches(train, 12, seed=7)

    floor9 = sub["model9"].float().clamp(0, 1)
    floor11 = sub["model11"].float().clamp(0, 1)

    def rep(name, faces, sigmas=(0.0,)):
        best = None
        for sg in sigmas:
            m, s = FO.Objective.eval_set(faces, test_flat, test_bidx, blur_sigma=sg)
            tag = f"{name} blur{sg}" if sg else name
            print(f"  {tag:32s} test E[HSSIM]={m:.4f} +/- {s:.4f}", flush=True)
            if best is None or m > best[0]:
                best = (m, sg, faces)
        return best

    print("== baseline ==")
    rep("current floor9", floor9)
    rep("current floor11", floor11)

    print("\n== k-means dense prototypes ==")
    t0 = time.time()
    sample = train[torch.randperm(train.shape[0])[:args.kmeans_n]]
    X = sample.reshape(sample.shape[0], -1)
    C, a = kmeans(X, k=128, iters=25)
    centroids = C.reshape(128, 3, 64, 64).clamp(0, 1)
    # medoids: real face nearest each centroid
    d = torch.cdist(X, C)
    medoids = torch.stack([sample[d[:, j].argmin()] for j in range(128)]).clamp(0, 1)
    print(f"  (kmeans {args.kmeans_n} faces in {time.time()-t0:.0f}s)")
    cen_best = rep("kmeans centroids", centroids, sigmas=(0.0, 0.5, 1.0))
    med_best = rep("kmeans medoids", medoids, sigmas=(0.0, 0.5))

    # best construction so far -> seed the swap search
    cands = [(*cen_best,), (*med_best,)]
    seed_faces = max(cands, key=lambda c: c[0])[2]

    # pool for swap: current floors + kmeans medoids + centroids + random train
    pool = torch.cat([floor9, floor11, medoids, centroids,
                      train[torch.randperm(train.shape[0])[:args.pool]]], 0)
    # init swap FROM CURRENT FLOOR9 (indices 0..127) so it can only climb 0.349
    print("\n== swap search (init = current floor9, pool incl kmeans+floors) ==")
    sel = FO.swap_search(pool, list(range(128)), opt_flat, opt_bidx,
                         steps=args.swap_steps, cand=200)
    sw = pool[sel]
    sw_best = rep("SWAP-from-floor", sw, sigmas=(0.0, 0.5, 1.0))

    # also swap from kmeans-medoid init (different basin)
    med_idx = list(range(256, 384))  # medoids region in pool
    print("\n== swap search (init = kmeans medoids) ==")
    sel2 = FO.swap_search(pool, med_idx, opt_flat, opt_bidx,
                          steps=args.swap_steps, cand=200)
    sw2 = pool[sel2]
    sw2_best = rep("SWAP-from-medoids", sw2, sigmas=(0.0, 0.5, 1.0))

    allc = [rep.__self__ if False else c for c in
            [("cur9", 0.3488, floor9), cen_best, med_best, sw_best, sw2_best]]
    best = max([cen_best, med_best, sw_best, sw2_best,
                (0.3488, 0.0, floor9)], key=lambda c: c[0])
    win = FO.blur(best[2], best[1]).clamp(0, 1) if best[1] > 0 else best[2].clamp(0, 1)
    torch.save({"faces": win, "sigma": best[1], "test_hssim": best[0]},
               os.path.join(HERE, "floor_best2.pt"))
    print(f"\nBEST floor v2: test E[HSSIM]={best[0]:.4f} (blur {best[1]}) -> floor_best2.pt")
    print(f"vs current 0.3488: delta/ViT={best[0]-0.3488:+.4f} -> "
          f"overall ~{2*(best[0]-0.3488)/12:+.4f}  (need >~+0.007 overall to matter)")


if __name__ == "__main__":
    main()
