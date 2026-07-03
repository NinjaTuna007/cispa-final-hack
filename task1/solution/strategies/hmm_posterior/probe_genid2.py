#!/usr/bin/env python3
"""Generator-identity model sweep: compare candidate (model, precision) caches
against the fp64 fp32-7B baseline on LABELED spans (train+validation).

For each candidate cache directory under task1/solution/common/fullargmax_*_cache/
we compute, per labeled span (len>=10), the best-key rank-0 hit rate (same
definition as probe_genid.py). We then compare distributions across models to
see whether any candidate pushes argmax-family (gumbel/textseal) spans toward
~1.0 hit rate, which would indicate that candidate is the true generator.

Also reports: per-span winner-model agreement, and where in the span misses
cluster (start vs rest) for the best available model.

Usage: python3 probe_genid2.py
"""
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOLUTION = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, SOLUTION)
from common import data  # noqa: E402

COMMON = os.path.join(SOLUTION, "common")

CANDIDATES = [
    ("7b_fp32", "fullargmax_fp64_cache"),
    ("7b_bf16", "fullargmax_7bbf16_cache"),
    ("3b_fp32", "fullargmax_3b_cache"),
    ("1.5b_fp32", "fullargmax_15b_cache"),
    ("0.5b_fp32", "fullargmax_05b_cache"),
]


def load_fam(cache_dir, split):
    out = {}
    for fp in glob.glob(os.path.join(cache_dir, f"{split}_shard*.npz")):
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


def per_model_spans(cache_dir):
    """Returns list of (split, doc, i, length, best_key, best_rate, ta, tb, g,
    hits_g_array_over_span) for each labeled span len>=10."""
    rates = []
    for split in ("train", "validation"):
        if not os.path.isdir(cache_dir):
            continue
        fam = load_fam(cache_dir, split)
        rows = data.load(split)
        for r in rows:
            d = fam.get(r["document_id"])
            if d is None:
                continue
            y = np.asarray(r["labels"], int)
            hits = {}
            for kn in ("g", "ta", "tb"):
                key = f"rank_{kn}"
                if key not in d:
                    continue
                hits[kn] = (d[key] == 0)
            if not hits:
                continue
            for (i, j) in spans_of(y):
                if j - i < 10:
                    continue
                per_key = {kn: hits[kn][i:j].mean() for kn in hits}
                best_key = max(per_key, key=per_key.get)
                rates.append({
                    "split": split, "doc": r["document_id"], "i": i,
                    "len": j - i, "best_key": best_key,
                    "best_rate": per_key[best_key],
                    "g": per_key.get("g"), "ta": per_key.get("ta"),
                    "tb": per_key.get("tb"),
                    "g_hits": hits.get("g", np.zeros(0, bool))[i:j] if "g" in hits else None,
                })
    return rates


def print_dist(name, rates_field, label):
    arr = np.array(rates_field)
    n = len(arr)
    if n == 0:
        print(f"  {label}: no spans")
        return
    print(f"  {label}: n={n} mean={arr.mean():.3f} median={np.median(arr):.3f} "
          f">=0.95: {100*(arr>=0.95).mean():.1f}%  >=0.9: {100*(arr>=0.9).mean():.1f}%  "
          f">=0.8: {100*(arr>=0.8).mean():.1f}%  top-half-mean: "
          f"{np.sort(arr)[n//2:].mean():.3f}")


def main():
    all_results = {}
    for tag, cache_name in CANDIDATES:
        cache_dir = os.path.join(COMMON, cache_name)
        rates = per_model_spans(cache_dir)
        all_results[tag] = rates
        print(f"=== {tag} ({cache_dir}) ===")
        if not rates:
            print("  MISSING/EMPTY cache, skipped")
            continue
        best = [x["best_rate"] for x in rates]
        print_dist(tag, best, "best-key rate (all spans)")
        # split by best_key family across the *baseline* (7b_fp32) to avoid
        # circularity: use each candidate's own best_key selection though,
        # since we want "does this candidate explain argmax spans better"
        g_rates = [x["g"] for x in rates if x["g"] is not None]
        ta_rates = [x["ta"] for x in rates if x["ta"] is not None]
        tb_rates = [x["tb"] for x in rates if x["tb"] is not None]
        print_dist(tag, g_rates, "gumbel-key rate")
        print_dist(tag, ta_rates, "textseal-A rate")
        print_dist(tag, tb_rates, "textseal-B rate")
        gumbel_best_spans = [x for x in rates if x["best_key"] == "g"]
        if gumbel_best_spans:
            gb = [x["best_rate"] for x in gumbel_best_spans]
            print_dist(tag, gb, f"spans where g is best-key (n={len(gb)})")
        print()

    # cross-model: for spans present in ALL candidates, whose g-rate is highest?
    baseline_rates = all_results.get("7b_fp32", [])
    if baseline_rates:
        keyfn = lambda x: (x["split"], x["doc"], x["i"])
        common_keys = None
        per_tag_dict = {}
        for tag, _ in CANDIDATES:
            rr = all_results.get(tag, [])
            if not rr:
                continue
            dd = {keyfn(x): x for x in rr}
            per_tag_dict[tag] = dd
            ks = set(dd.keys())
            common_keys = ks if common_keys is None else (common_keys & ks)
        if common_keys:
            common_keys = sorted(common_keys)
            print(f"=== cross-model comparison on {len(common_keys)} common spans ===")
            winners = {tag: 0 for tag in per_tag_dict}
            deltas = []
            for k in common_keys:
                vals = {tag: per_tag_dict[tag][k]["best_rate"] for tag in per_tag_dict}
                w = max(vals, key=vals.get)
                winners[w] += 1
            print("  per-span best_rate winner counts:", winners)

            # focus: gumbel-family spans as labeled by baseline's best_key
            gum_keys = [k for k in common_keys if per_tag_dict["7b_fp32"][k]["best_key"] == "g"]
            print(f"  ({len(gum_keys)} spans are gumbel-best under 7b_fp32 baseline)")
            for tag in per_tag_dict:
                gvals = [per_tag_dict[tag][k]["g"] for k in gum_keys
                         if per_tag_dict[tag][k]["g"] is not None]
                if gvals:
                    print_dist(tag, gvals, f"{tag}: gumbel-key rate on baseline-gumbel spans")

    # structural: miss position analysis for the best available argmax model
    print("\n=== miss-position structure (7b_fp32, gumbel-best spans) ===")
    gum_spans = [x for x in baseline_rates if x["best_key"] == "g" and x["g_hits"] is not None]
    if gum_spans:
        start_hit = np.mean([x["g_hits"][0] for x in gum_spans])
        rest_hit = np.mean(np.concatenate([x["g_hits"][1:] for x in gum_spans if len(x["g_hits"]) > 1]))
        print(f"  first-position hit rate: {start_hit:.3f}  rest-of-span hit rate: {rest_hit:.3f}")
        # positions 0,1,2,3 vs rest
        for pos in range(4):
            vals = [x["g_hits"][pos] for x in gum_spans if len(x["g_hits"]) > pos]
            if vals:
                print(f"  position {pos} hit rate: {np.mean(vals):.3f} (n={len(vals)})")
        # repeat rate: given a miss at position t, is position t+1 also a miss more than baseline?
        run_lens = []
        for x in gum_spans:
            h = x["g_hits"]
            miss = ~h
            # count run lengths of consecutive misses
            cur = 0
            for m in miss:
                if m:
                    cur += 1
                else:
                    if cur > 0:
                        run_lens.append(cur)
                    cur = 0
            if cur > 0:
                run_lens.append(cur)
        if run_lens:
            rl = np.array(run_lens)
            print(f"  miss run-lengths: mean={rl.mean():.2f} median={np.median(rl):.1f} "
                  f"max={rl.max()} (n_runs={len(rl)}) -- if ~1.0 misses are iid noise; "
                  f">1.5 suggests bursty/contextual misses")


if __name__ == "__main__":
    main()
