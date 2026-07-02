#!/usr/bin/env python3
"""Cluster sweep: entropy-weighted TextSeal+Gumbel hyperparameters.

Grid over (entropy_model, scheme, H_win) on train+val pooled TPR@0.1%FPR.
GPU-free except entropy must be pre-cached. Writes results JSON for the
best config to pick for resubmission.

Usage (on cluster):
  python sweep_entropy.py --data_dir /path/to/watermark_localization/solution
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

# allow running from cluster copy
ap_pre = argparse.ArgumentParser(add_help=False)
ap_pre.add_argument("--data_dir", default=".")
args_pre, _ = ap_pre.parse_known_args()
SOLUTION = os.path.abspath(args_pre.data_dir)
sys.path.insert(0, SOLUTION)
sys.path.insert(0, os.path.join(SOLUTION, "strategies", "textseal_gumbel_entropy"))

from common import data, metric, entropy  # noqa: E402
import wm_detect_entropy as we  # noqa: E402


def eval_cfg(docs, scheme, h, t0=0.5, power=None):
    """docs: list of dict with token_ids, labels, document_id, H array."""
    Zs, Ys = [], []
    for d in docs:
        Hdoc = d["H"]
        if scheme == "sqrt":
            fH = np.sqrt(np.maximum(Hdoc, 0.0))
        elif scheme == "none":
            fH = np.ones_like(Hdoc)
        elif scheme == "textseal":
            lo, hi = float(np.percentile(Hdoc, 0)), float(np.percentile(Hdoc, 100))
            if hi <= lo:
                hi = lo + 1.0
            hn = np.clip((Hdoc - lo) / (hi - lo), 0, 1)
            fH = 0.1 + 0.9 * hn
        elif scheme == "power":
            p = power if power is not None else 0.5
            fH = np.power(np.maximum(Hdoc, 0.0), p)
        else:
            raise ValueError(scheme)
        zg = we.weighted_gated_center_z(d["sg"], d["mg"], fH, we.THETA_GUMBEL, h, t0)
        zt = we.weighted_gated_center_z(d["st"], d["mt"], fH, we.THETA_TEXTSEAL, h, t0)
        Zs.append(np.maximum(zg, zt))
        Ys.append(d["y"])
    z = np.concatenate(Zs)
    y = np.concatenate(Ys)
    return metric.tpr_at_fpr(z, y, 0.001)


def precompute(split, model):
    rows = data.load(split)
    Hmap = entropy.load_entropy(split, model)
    docs = []
    for r in rows:
        t = np.asarray(r["token_ids"], dtype=np.int64)
        docs.append(dict(
            sg=we.raw_gumbel(t), st=we.raw_textseal(t),
            mg=we.novelty_mask(t, we.GUMBEL_NGRAM, "v2"),
            mt=we.novelty_mask(t, we.TS_NGRAM, "v2"),
            H=np.asarray(Hmap[r["document_id"]], float),
            y=np.asarray(r["labels"], int),
        ))
    return docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=SOLUTION)
    ap.add_argument("--out", default="sweep_results.json")
    args = ap.parse_args()

    models = [
        "Qwen/Qwen2.5-0.5B-Instruct",
        "Qwen/Qwen2.5-7B-Instruct",
    ]
    schemes = ["none", "sqrt", "textseal"]
    powers = [0.4, 0.5, 0.6, 0.7]
    hs = list(range(14, 35, 2))

    results = []
    t0 = time.time()
    for model in models:
        try:
            tr = precompute("train", model)
            va = precompute("validation", model)
        except FileNotFoundError as e:
            print(f"skip {model}: {e}")
            continue
        docs = tr + va
        for scheme in schemes:
            cfg_hs = hs if scheme != "none" else [22, 26]
            for h in cfg_hs:
                if scheme == "power":
                    continue
                v = eval_cfg(docs, scheme, h)
                results.append(dict(model=model, scheme=scheme, h=h, power=None,
                                    pooled_tpr=v))
                print(f"  {model.split('/')[-1]:20s} {scheme:8s} H={h:2d} -> {v:.4f}")
            if scheme == "sqrt":
                for p in powers:
                    if p == 0.5:
                        continue
                    for h in [18, 20, 22, 24, 26, 28]:
                        # inline power weighting
                        Zs, Ys = [], []
                        for d in docs:
                            fH = np.power(np.maximum(d["H"], 0.0), p)
                            zg = we.weighted_gated_center_z(d["sg"], d["mg"], fH, we.THETA_GUMBEL, h)
                            zt = we.weighted_gated_center_z(d["st"], d["mt"], fH, we.THETA_TEXTSEAL, h)
                            Zs.append(np.maximum(zg, zt))
                            Ys.append(d["y"])
                        v = metric.tpr_at_fpr(np.concatenate(Zs), np.concatenate(Ys), 0.001)
                        results.append(dict(model=model, scheme="power", h=h, power=p,
                                            pooled_tpr=v))
                        print(f"  {model.split('/')[-1]:20s} power={p} H={h:2d} -> {v:.4f}")

    results.sort(key=lambda x: -x["pooled_tpr"])
    out = dict(elapsed_s=time.time() - t0, n_configs=len(results),
               best=results[0] if results else None, all=results)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nBEST: {results[0]}")
    print(f"wrote {args.out} in {out['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
