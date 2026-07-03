"""Diagnostic over the delivered generated/ candidate pools (bootstrapped-from-A).
Confirms layout, learns the teammates' flip convention, cross-checks their MSE,
and measures best-achievable per-image quality. No GPU/Modal."""
import numpy as np, glob, os
from pathlib import Path
import golden as G

GEN = G.TASK_DIR / "generated"
# generated subfolder -> (BLOCK, dst class, source low index)
MAP = {"mn": ("MN", "N", 0), "nm": ("NM", "M", 300), "gm": ("GM", "M", 600)}

def load_block(sub):
    chunks = sorted(glob.glob(str(GEN / sub / "cand_*.npz")),
                    key=lambda p: int(os.path.basename(p).split("_")[1]))
    parts = [np.load(c) for c in chunks]
    out = {k: np.concatenate([p[k] for p in parts], 0)
           for k in ["images","src_ids","delta","la","lrec","mse","flip","cls"]}
    return out

refs = G.load_refs()
for sub,(block,dst,lo) in MAP.items():
    d = load_block(sub)
    img, sid = d["images"], d["src_ids"]
    la, delta, mse, flip = d["la"], d["delta"], d["mse"], d["flip"]
    n, k = flip.shape
    print(f"\n=== {sub} -> {block} (dst={dst}, src refs {lo}..{lo+299})  images{img.shape} ===")
    assert np.array_equal(sid, np.arange(lo, lo+300)), f"src_ids mismatch: {sid[:5]}..{sid[-3:]}"
    print(f"  variants/img={k}  overall flip rate={flip.mean():.3f}  per-variant={[round(flip[:,j].mean(),2) for j in range(k)]}")
    # their flip vs signals
    ft, ff = flip.reshape(-1), ~flip.reshape(-1)
    dl, laf = delta.reshape(-1), la.reshape(-1)
    if ft.any():
        print(f"  flip=1: delta[{dl[ft].min():.1f},{dl[ft].max():.1f}] med {np.median(dl[ft]):.1f} | la med {np.median(laf[ft]):.2f} | lrec med {np.median(d['lrec'].reshape(-1)[ft]):.4f}")
    if ff.any():
        print(f"  flip=0: delta[{dl[ff].min():.1f},{dl[ff].max():.1f}] med {np.median(dl[ff]):.1f} | la med {np.median(laf[ff]):.2f}")
    # MSE cross-check (mine vs theirs) on a sample
    rng = [(0,0),(10,3),(150,5),(299,2)]
    diffs = []
    for i,j in rng:
        my = float(((img[i,j].astype(np.float32)/255 - refs[sid[i]].astype(np.float32)/255)**2).mean())
        diffs.append(abs(my - float(mse[i,j])))
    print(f"  MSE check |mine-theirs| max={max(diffs):.2e} (theirs mse range [{mse.min():.4f},{mse.max():.4f}])")
    # best achievable per image using THEIR flip (option A)
    has = flip.any(1)
    big_mse = np.where(flip, mse, np.inf)
    best_mse = big_mse.min(1)                       # min mse among flips
    q_flip = 1 - best_mse[has]
    print(f"  images with >=1 flip: {has.sum()}/300  | among them mean quality(1-mse)={q_flip.mean():.4f} min={q_flip.min():.4f}")
    proj_A = (1 - np.where(flip, mse, 1.0).min(1))   # if no flip -> quality of best-mse anyway (but scores 0)
    proj = np.where(has, 1 - best_mse, 0.0).mean()
    print(f"  block projected E[score] (option A, no-flip=0) = {proj:.4f}   -> block contributes {proj*300/1800:.4f} to total")
