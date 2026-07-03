#!/usr/bin/env python3
"""Decorrelation batch: NO 4879/4870 (already internal blends), anchor 4763+fable+b8."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FRIENDS = HERE.parent / "friends"
import sys
sys.path.insert(0, str(HERE.parents[1]))
from common import data  # noqa: E402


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


def blend(files, weights, order, rows):
    vecs = [zn(load_jsonl(f, order)) for f in files]
    w = np.asarray(weights, float)
    w /= w.sum()
    flat = sum(wi * v for wi, v in zip(w, vecs))
    return flat


def main():
    te = data.load("test")
    order = [r["document_id"] for r in te]
    b8 = HERE / "scores_test_hsmm_blend8.jsonl"
    b13 = HERE / "scores_test_hsmm_blend13.jsonl"
    f4083 = FRIENDS / "0_4083.jsonl"
    f4763 = FRIENDS / "0_4763.jsonl"
    f4858b = FRIENDS / "0_4858b.jsonl"
    f4861 = FRIENDS / "0_4861.jsonl"
    f4705 = FRIENDS / "0_4705.jsonl"
    f4856 = FRIENDS / "0_4856.jsonl"
    f4711 = FRIENDS / "0_4711.jsonl"

    out = HERE / "final_blends"
    out.mkdir(exist_ok=True)
    configs = [
        ("nodecor_63f8", [f4763, f4083, b8], [2, 2, 2]),
        ("nodecor_63f8b", [f4763, f4083, f4858b, b8], [2, 1, 1, 2]),
        ("nodecor_63f861", [f4763, f4083, f4861, b8], [2, 1, 1, 2]),
        ("nodecor_63f705", [f4763, f4083, f4705, b8], [2, 1, 1, 2]),
        ("nodecor_63f856", [f4763, f4083, f4856, b8], [2, 1, 1, 2]),
        ("nodecor_63f711", [f4763, f4083, f4711, b8], [2, 1, 1, 2]),
        ("nodecor_5way", [f4763, f4083, f4858b, f4861, b8], [2, 1, 1, 1, 2]),
        ("nodecor_63f13", [f4763, f4083, b13], [2, 1, 2]),
        ("nodecor_f8only", [f4083, b8], [1, 2]),
        ("nodecor_63only_b8", [f4763, b8], [1, 2]),
    ]
    for tag, files, w in configs:
        flat = blend(files, w, order, te)
        write_blend(flat, te, out / f"{tag}.jsonl")
        print(tag, w)


if __name__ == "__main__":
    main()
