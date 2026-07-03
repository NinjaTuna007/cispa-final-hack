#!/usr/bin/env python3
"""Blend an EXTERNAL scores_test jsonl (e.g. a teammate's model) with our
cached ensemble members (/tmp/mega15_cache/*.pkl or any local scores jsonl).

Why: the standing 0.4688 (submitted off-box ~21:40) is unreachable from our
local model space (needs val~0.50 at our 0.88-0.93 transfer; we top at
0.4684) — it almost certainly blends a teammate's orthogonal model with our
pushed scores. Given their score file, this script produces better-weighted
blends including our strongest members (count-HMM A, cond-margin B,
joint-margin M2), which the mystery blend likely didn't use all of.

External members carry NO train/val scores -> local gating is impossible;
candidates go straight to the leaderboard (zero-downside, best-kept, ~5 min
cooldown). Keep weights coarse (1:1, 2:1, 1:2...) to avoid public-overfit —
the FINAL ranking uses the private 70%.

Usage:
  python3 blend_external.py TEAMMATE.jsonl 1 1        # ext:ours = 1:1 vs mega15-avg
  python3 blend_external.py TEAMMATE.jsonl 1 2 --ours blendW
  python3 blend_external.py A.jsonl B.jsonl 1 1 1 --ours none   # ext-only blend
Writes scores_test_extblend.jsonl (z-normalized weighted sum, then linear
[0,1] map). Validate + submit via common.submit as usual.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOLUTION = HERE.parents[1]
sys.path.insert(0, str(SOLUTION))
from common import data  # noqa: E402

CACHE = Path("/tmp/mega15_cache")


def load_jsonl_scores(path, order):
    m = {}
    with open(path) as fh:
        for line in fh:
            d = json.loads(line)
            m[d["document_id"]] = np.asarray(d["scores"], float)
    return [m[did] for did in order]


def our_member(name, order):
    """'mega15' = z-avg of all 15 cached members; 'blendW' = 2:1:2 of the
    single best cfg per arch; 'A'/'B'/'M2' = 5-cfg z-avg of one arch."""
    def zavg(arrs):
        pooled = [np.concatenate(a) for a in arrs]
        zs = []
        for p_ in pooled:
            zs.append((p_ - p_.mean()) / (p_.std() + 1e-12))
        return np.mean(zs, axis=0)

    groups = {"A": [], "B": [], "M2": []}
    for fp in sorted(CACHE.glob("*.pkl")):
        arch = fp.stem.rsplit("_", 1)[0]
        with open(fp, "rb") as fh:
            _tr, _va, te = pickle.load(fh)
        groups[arch].append([np.asarray(x, float) for x in te])
    lens = [len(x) for x in groups["A"][0]]

    def arch_z(a):
        return zavg(groups[a])

    if name in groups:
        flat = arch_z(name)
    elif name == "mega15":
        za, zb, zm = arch_z("A"), arch_z("B"), arch_z("M2")
        flat = (2 * za + zb + 2 * zm) / 5.0
    else:
        raise SystemExit(f"unknown --ours {name}; use A|B|M2|mega15")
    out, i = [], 0
    for L in lens:
        out.append(flat[i:i + L]); i += L
    return out


def main():
    argv = list(sys.argv[1:])
    ours = "mega15"
    if "--ours" in argv:
        i = argv.index("--ours")
        ours = argv[i + 1]
        del argv[i:i + 2]
    args = [a for a in argv if not a.startswith("--")]
    files = [a for a in args if a.endswith(".jsonl")]
    weights = [float(a) for a in args if not a.endswith(".jsonl")]

    rows = data.load("test")
    order = [r["document_id"] for r in rows]
    members = [load_jsonl_scores(f, order) for f in files]
    if ours != "none":
        members.append(our_member(ours, order))
    assert len(weights) == len(members), (len(weights), len(members))

    pooled = [np.concatenate(m) for m in members]
    zs = [(p - p.mean()) / (p.std() + 1e-12) for p in pooled]
    w = np.asarray(weights, float); w /= w.sum()
    blend = sum(wi * zi for wi, zi in zip(w, zs))
    lo, hi = blend.min(), blend.max()
    blend01 = (blend - lo) / (hi - lo + 1e-12)

    out = HERE / "scores_test_extblend.jsonl"
    i = 0
    with open(out, "w") as fh:
        for r in rows:
            n = len(r["token_ids"])
            sc = np.round(blend01[i:i + n], 6); i += n
            fh.write(json.dumps({"document_id": r["document_id"],
                                 "scores": [float(v) for v in sc]},
                                separators=(",", ":")) + "\n")
    print(f"wrote {out}  members={files} + ours={ours}  weights={list(w)}")


if __name__ == "__main__":
    main()
