#!/usr/bin/env python3
"""Generator-identity probe: on LABELED spans, per-span rank-0 hit rates
per key (fp64 cache). If the generator were Qwen2.5-7B @ tau=1/topp=1,
spans of family F should hit F's key ~100% (Gumbel-max decode is
deterministic). Distribution of per-span best-key hit rates tells us:
  ~1.0        -> generator matches our model; EM pollution explains tables
  ~0.6-0.8    -> systematic mismatch (different model size / precision /
                 sampling) -> model-sweep on the cluster is warranted
Also splits by p-bin to see WHERE misses happen.
"""
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOLUTION = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, SOLUTION)
from common import data  # noqa: E402

CACHE = os.path.join(SOLUTION, "common", "fullargmax_fp64_cache")


def load_fam(split):
    out = {}
    for fp in glob.glob(os.path.join(CACHE, f"{split}_shard*.npz")):
        z = np.load(fp)
        for k in z.files:
            doc, kind = k.rsplit("/", 1)
            out.setdefault(doc, {})[kind] = z[k]
    return out


def spans_of(y):
    y = np.asarray(y, int)
    d = np.diff(np.concatenate([[0], y, [0]]))
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0]
    return list(zip(starts, ends))


def main():
    rates_all = []
    for split in ("train", "validation"):
        fam = load_fam(split)
        rows = data.load(split)
        for r in rows:
            d = fam.get(r["document_id"])
            if d is None:
                continue
            y = np.asarray(r["labels"], int)
            hits = {kn: (d[f"rank_{kn}"] == 0) for kn in ("g", "ta", "tb")}
            for (i, j) in spans_of(y):
                if j - i < 10:
                    continue
                per_key = {kn: hits[kn][i:j].mean() for kn in hits}
                best_key = max(per_key, key=per_key.get)
                rates_all.append((split, r["document_id"], i, j - i,
                                  best_key, per_key[best_key],
                                  per_key["ta"], per_key["tb"]))
    rates = np.array([x[5] for x in rates_all])
    print(f"{len(rates)} labeled spans (len>=10), best-key rank-0 hit rate:")
    for lo, hi in ((0.95, 1.01), (0.8, 0.95), (0.6, 0.8), (0.4, 0.6),
                   (0.2, 0.4), (0.0, 0.2)):
        m = ((rates >= lo) & (rates < hi)).sum()
        print(f"  [{lo:.2f},{hi:.2f}): {m:4d} spans ({100*m/len(rates):.1f}%)")
    print(f"  mean {rates.mean():.3f}  median {np.median(rates):.3f}")
    # dual-key textseal: max of mixture
    ts_mix = np.array([0.5 * x[6] + 0.5 * x[7] for x in rates_all])
    print(f"  (textseal 0.5a+0.5b mixture rate: mean {ts_mix.mean():.3f})")
    # the high-hit spans by key
    for kn in ("g", "ta", "tb"):
        sel = [x for x in rates_all if x[4] == kn]
        if sel:
            rr = np.array([x[5] for x in sel])
            print(f"  best-key={kn}: {len(sel)} spans, "
                  f"mean {rr.mean():.3f}, >=0.9: {(rr>=0.9).mean()*100:.0f}%")


if __name__ == "__main__":
    main()
