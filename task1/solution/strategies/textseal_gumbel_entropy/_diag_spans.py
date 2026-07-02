#!/usr/bin/env python3
"""Empirical premise check for textseal_for_dummies.md Section 6 (localized
detection). Section 6 only *helps* when watermarked regions are (a) of VARIED
length and (b) mismatched to a single fixed window scale (our shipped detector
uses one half-width H=22 => a ~45-token window). Before implementing the
multi-scale dyadic cover, measure whether that premise actually holds here.

Reports, over train+val labeled docs:
  - distribution of contiguous watermarked RUN lengths (the spans §6 localizes)
  - distribution of contiguous UNwatermarked gap lengths
  - watermarked fraction rho per doc (§6.5 crossover uses rho)
  - how well a fixed window 2H=44 matches those runs (too big -> dilution on
    short runs; too small -> underpowered on long runs)
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOLUTION_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, SOLUTION_DIR)

from common import data  # noqa: E402


def runs(labels):
    """Return (watermarked_run_lengths, gap_run_lengths) for a 0/1 label array."""
    y = np.asarray(labels, dtype=int)
    if len(y) == 0:
        return [], []
    # boundaries where the value changes
    change = np.flatnonzero(np.diff(y) != 0) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(y)]])
    wm, gap = [], []
    for s, e in zip(starts, ends):
        (wm if y[s] == 1 else gap).append(int(e - s))
    return wm, gap


def pct(a, ps=(0, 5, 10, 25, 50, 75, 90, 95, 100)):
    a = np.asarray(a, dtype=float)
    if len(a) == 0:
        return "  (none)"
    return "  ".join(f"p{p}={np.percentile(a, p):.0f}" for p in ps)


def main():
    all_wm, all_gap, rhos, ntok = [], [], [], []
    n_runs_per_doc = []
    for split in ("train", "validation"):
        rows = data.load(split)
        for r in rows:
            y = np.asarray(r["labels"], dtype=int)
            wm, gap = runs(y)
            all_wm += wm
            all_gap += gap
            rhos.append(y.mean())
            ntok.append(len(y))
            n_runs_per_doc.append(len(wm))

    all_wm = np.asarray(all_wm)
    all_gap = np.asarray(all_gap)
    rhos = np.asarray(rhos)
    ntok = np.asarray(ntok)
    nrp = np.asarray(n_runs_per_doc)

    print(f"docs={len(rhos)}  tokens={ntok.sum()}  mean rho(wm frac)={rhos.mean():.3f}")
    print(f"doc length: {pct(ntok)}")
    print(f"per-doc watermarked-fraction rho: {pct(rhos*100)}  (as %)")
    print(f"per-doc # watermarked runs: {pct(nrp)}\n")

    print(f"WATERMARKED run lengths (n={len(all_wm)}):")
    print(f"  {pct(all_wm)}")
    print(f"  mean={all_wm.mean():.1f}  #runs<=10={np.sum(all_wm<=10)}  "
          f"#runs>=200={np.sum(all_wm>=200)}\n")

    print(f"UNwatermarked gap lengths (n={len(all_gap)}):")
    print(f"  {pct(all_gap)}")
    print(f"  mean={all_gap.mean():.1f}\n")

    # fixed-window match: our centered window is [i-H, i+H], 2H+1 = 45 tokens.
    W = 45
    frac_short = np.mean(all_wm < W)     # runs the window over-covers (dilution)
    frac_long = np.mean(all_wm > 2 * W)  # runs the window can't span (underpower)
    tok_short = all_wm[all_wm < W].sum() / all_wm.sum()
    tok_long = all_wm[all_wm > 2 * W].sum() / all_wm.sum()
    print(f"vs fixed window 2H+1={W}:")
    print(f"  runs shorter than one window ({W}): {frac_short:.1%} of runs, "
          f"{tok_short:.1%} of wm tokens  -> window dilutes these with null nbrs")
    print(f"  runs longer than 2 windows ({2*W}): {frac_long:.1%} of runs, "
          f"{tok_long:.1%} of wm tokens  -> single window underpowered on these")

    # dyadic scale coverage suggestion (L0 = smallest power of 2 >= L_min=some floor)
    print("\ndyadic scale span (§6.2): watermarked runs range "
          f"[{all_wm.min()}, {all_wm.max()}] -> "
          f"~{int(np.ceil(np.log2(max(all_wm.max(),1)/max(all_wm.min(),1))))+1} octaves")


if __name__ == "__main__":
    main()
