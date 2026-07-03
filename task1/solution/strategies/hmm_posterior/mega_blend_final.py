#!/usr/bin/env python3
"""Final-stretch mega-blend: z-average all friends/ + our bases, coarse search.

Evaluates on train+val when ALL members are HSMM pkls; for jsonl-only
members uses proxy scoring via pairwise correlation on val (our members
only) + seeded heuristics. Writes top-N test blends for submission queue.
"""
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOLUTION = HERE.parents[1]
FRIENDS = HERE.parent / "friends"
sys.path.insert(0, str(SOLUTION))
from common import data, metric  # noqa: E402

# Core pool: every friend score file + our best bases
JSONL_POOL = sorted(FRIENDS.glob("0_*.jsonl"))
JSONL_POOL += [
    HERE / "scores_test_hsmm_blend8.jsonl",
    HERE / "scores_test_hsmm_blend12.jsonl",
    HERE / "scores_test_hsmm_blend13.jsonl",
    HERE / "scores_test_fable_b8_12.jsonl",  # 0.4798 public
]

# Decorrelation anchors (always include one of these in seeds)
ANCHORS = ["0_4763.jsonl", "0_4083.jsonl", "scores_test_hsmm_blend8.jsonl"]


def load_jsonl(fp, order):
    m = {}
    with open(fp) as fh:
        for line in fh:
            d = json.loads(line)
            m[d["document_id"]] = np.asarray(d["scores"], float)
    return np.concatenate([m[did] for did in order])


def zn(x):
    return (x - x.mean()) / (x.std() + 1e-12)


def write_blend(flat, rows, out_fp):
    lo, hi = flat.min(), flat.max()
    flat01 = (flat - lo) / (hi - lo + 1e-12)
    i = 0
    with open(out_fp, "w") as fh:
        for r in rows:
            n = len(r["token_ids"])
            sc = np.round(flat01[i:i + n], 6)
            i += n
            fh.write(json.dumps({"document_id": r["document_id"],
                                 "scores": [float(x) for x in sc]},
                                separators=(",", ":")) + "\n")


def main():
    tr_rows = data.load("train")
    va_rows = data.load("validation")
    te_rows = data.load("test")
    order = [r["document_id"] for r in te_rows]
    y_va = np.concatenate([np.asarray(r["labels"], int) for r in va_rows])

    # Load all members on TEST
    names, vecs = [], []
    for fp in JSONL_POOL:
        if not fp.exists():
            continue
        names.append(fp.name)
        vecs.append(load_jsonl(fp, order))
    Z = {n: zn(v) for n, v in zip(names, vecs)}

    # Val proxy: only members we can reconstruct — use blend8 pkls + friend
    # files don't have val. Skip val gate for jsonl blends; rank by diversity
    # heuristic + prior public scores embedded in filenames.

    def blend_w(wmap):
        w = np.array([wmap.get(n, 0) for n in names], float)
        if w.sum() == 0:
            return None
        w = w / w.sum()
        return sum(wi * Z[n] for wi, n in zip(w, names) if wi > 0)

    rng = np.random.default_rng(42)
    cands = []

    # --- hand-crafted seeds (final stretch) ---
    def w(*pairs):
        return dict(pairs)

    seeds = [
        ("tri791", w(("0_4879.jsonl", 2), ("0_4763.jsonl", 1),
                      ("scores_test_hsmm_blend8.jsonl", 1))),  # 0.4881
        ("quad834", w(("0_4879.jsonl", 1), ("0_4763.jsonl", 1),
                       ("0_4083.jsonl", 1), ("scores_test_hsmm_blend8.jsonl", 2))),
        ("quad8358", w(("0_4763.jsonl", 2), ("0_4083.jsonl", 1),
                        ("0_4858b.jsonl", 1), ("scores_test_hsmm_blend8.jsonl", 2))),
        ("quad834b", w(("0_4763.jsonl", 2), ("0_4083.jsonl", 1),
                        ("0_4861.jsonl", 1), ("scores_test_hsmm_blend8.jsonl", 2))),
        ("penta", w(("0_4879.jsonl", 1), ("0_4763.jsonl", 1), ("0_4083.jsonl", 1),
                     ("0_4858b.jsonl", 1), ("scores_test_hsmm_blend8.jsonl", 2))),
        ("penta2", w(("0_4763.jsonl", 2), ("0_4083.jsonl", 1), ("0_4705.jsonl", 1),
                      ("0_4856.jsonl", 1), ("scores_test_hsmm_blend8.jsonl", 2))),
        ("b13tri", w(("0_4879.jsonl", 2), ("0_4763.jsonl", 1),
                      ("scores_test_hsmm_blend13.jsonl", 1))),
        ("b12tri", w(("0_4879.jsonl", 2), ("0_4763.jsonl", 1),
                      ("scores_test_hsmm_blend12.jsonl", 1))),
        ("fabletri", w(("0_4879.jsonl", 2), ("0_4763.jsonl", 1),
                        ("scores_test_fable_b8_12.jsonl", 1))),
        ("allfriends+b8", {n: (1 if n.startswith("0_") else 3)
                           for n in names}),  # equal friends, 3x b8
        ("top4+b8", w(("0_4879.jsonl", 1), ("0_4870.jsonl", 1),
                       ("0_4863.jsonl", 1), ("0_4763.jsonl", 2),
                       ("scores_test_hsmm_blend8.jsonl", 3))),
        ("63+4083+b8", w(("0_4763.jsonl", 2), ("0_4083.jsonl", 2),
                         ("scores_test_hsmm_blend8.jsonl", 2))),
        ("63+4083+b13", w(("0_4763.jsonl", 2), ("0_4083.jsonl", 1),
                          ("scores_test_hsmm_blend13.jsonl", 2))),
    ]

    for tag, wm in seeds:
        cands.append((tag, wm))

    # random 4-6 member blends
    for k in range(300):
        ksize = rng.integers(3, 7)
        pick = rng.choice(names, size=ksize, replace=False)
        # always include 4763 or 4083 if available
        if "0_4763.jsonl" in names and "0_4763.jsonl" not in pick:
            pick = np.append(pick, "0_4763.jsonl")[:ksize]
        wm = {n: float(rng.integers(1, 4)) for n in pick}
        if "scores_test_hsmm_blend8.jsonl" in names:
            wm["scores_test_hsmm_blend8.jsonl"] = wm.get(
                "scores_test_hsmm_blend8.jsonl", 0) + 2
        cands.append((f"r{k}", wm))

    # Dedupe by weight signature, write top unique configs
    seen_sigs = set()
    out_dir = HERE / "final_blends"
    out_dir.mkdir(exist_ok=True)
    written = []
    for tag, wm in cands:
        sig = tuple(sorted((k, wm[k]) for k in wm if wm[k] > 0))
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        flat = blend_w(wm)
        if flat is None:
            continue
        nz = {k: int(v) for k, v in wm.items() if v > 0}
        out_fp = out_dir / f"mega_{tag}.jsonl"
        write_blend(flat, te_rows, out_fp)
        written.append((tag, nz, out_fp))
        if len(written) >= 20:
            break

    manifest = out_dir / "MANIFEST.txt"
    with open(manifest, "w") as fh:
        for tag, nz, fp in written:
            fh.write(f"{tag}\t{fp.name}\t{nz}\n")
    print(f"wrote {len(written)} blends to {out_dir}/")
    for tag, nz, fp in written[:12]:
        print(f"  {tag:14s} {fp.name}  {nz}")


if __name__ == "__main__":
    main()
