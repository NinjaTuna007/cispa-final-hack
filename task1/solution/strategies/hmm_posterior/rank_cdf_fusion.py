#!/usr/bin/env python3
"""Rank / empirical-CDF fusion vs z-mean (Experiment B, local only)."""
from __future__ import annotations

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

# blend8 recipe (blend12.py)
B8 = ["plain", "cond", "joint", "condfam", "flat_A", "flat_B", "flat_M2"]
B8W = np.array([1, 1, 1, 3, 1, 1, 1], float)

# val proxy for friend tri stack
PROXY = ["cond", "condfam", "plain"]  # ~4879, 4763, fable
PROXYW = np.array([2, 1, 1], float)

VAL_BAR = 0.5110
WRITE_BAR = 0.5140


def zn(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / (x.std() + 1e-12)


def zn_docs(docs):
    pool = np.concatenate(docs)
    m, s = pool.mean(), pool.std() + 1e-12
    return [(np.asarray(d, float) - m) / s for d in docs]


def load_pkls(names):
    out = {}
    for nm in names:
        fp = Path(f"/tmp/hsmm_cache/{nm}.pkl")
        if not fp.exists():
            continue
        with open(fp, "rb") as fh:
            out[nm] = pickle.load(fh)
    import glob
    groups = {}
    for fp in sorted(glob.glob("/tmp/mega15_cache/*.pkl")):
        arch = os.path.basename(fp).rsplit("_", 1)[0]
        with open(fp, "rb") as fh:
            groups.setdefault(arch, []).append(pickle.load(fh))
    for arch, runs in groups.items():
        key = f"flat_{arch}"
        if key not in names:
            continue
        zs = [[zn_docs(tr), zn_docs(va), zn_docs(te)] for tr, va, te in runs]
        agg = []
        for si in range(3):
            nd = len(zs[0][si])
            docs = [np.mean([z[si][d] for z in zs], axis=0) for d in range(nd)]
            agg.append(zn_docs(docs))
        out[key] = tuple(agg)
    return out


def flat_docs(docs):
    return np.concatenate(docs)


def labels(split):
    rows = data.load(split)
    return np.concatenate([np.asarray(r["labels"], int) for r in rows]), rows


def z_blend(mats, w):
    w = np.asarray(w, float)
    w /= w.sum()
    return sum(wi * m for wi, m in zip(w, mats))


def fit_cdf(x):
    xs = np.sort(np.asarray(x, float))
    return xs


def apply_cdf(x, xs):
    return np.searchsorted(xs, np.asarray(x, float), side="right") / len(xs)


def per_doc_rank(mats, doc_lens):
    """Average normalized ranks per token across members."""
    out = []
    off = 0
    for L in doc_lens:
        ranks = []
        for m in mats:
            seg = m[off:off + L]
            order = np.argsort(np.argsort(seg))
            denom = max(L - 1, 1)
            ranks.append(order / denom)
        out.append(np.mean(ranks, axis=0))
        off += L
    return np.concatenate(out)


def write_jsonl(flat01, rows, path):
    lo, hi = flat01.min(), flat01.max()
    s = (flat01 - lo) / (hi - lo + 1e-12)
    i = 0
    with open(path, "w") as fh:
        for r in rows:
            n = len(r["token_ids"])
            sc = np.round(s[i:i + n], 6)
            i += n
            fh.write(json.dumps({"document_id": r["document_id"],
                                 "scores": [float(v) for v in sc]},
                                separators=(",", ":")) + "\n")


def load_jsonl(fp, order):
    m = {}
    with open(fp) as fh:
        for line in fh:
            d = json.loads(line)
            m[d["document_id"]] = np.asarray(d["scores"], float)
    return np.concatenate([m[did] for did in order])


def eval_split(name, scores, y):
    t = metric.tpr_at_fpr(scores, y, 0.001)
    print(f"  {name:28s}  TPR@0.1%FPR = {t:.4f}")
    return t


def main():
    pk = load_pkls(set(B8) | set(PROXY))
    names = [n for n in B8 if n in pk]
    w8 = B8W[: len(names)]
    proxy_names = [n for n in PROXY if n in pk]
    pw = PROXYW[: len(proxy_names)]

    results = {}
    for split_i, split in enumerate(("train", "validation")):
        y, rows = labels(split)
        lens = [len(r["token_ids"]) for r in rows]
        mats8 = [flat_docs([zn_docs(pk[n][split_i])[d] for d in range(len(rows))])
                 for n in names]
        mats_p = [flat_docs([zn_docs(pk[n][split_i])[d] for d in range(len(rows))])
                  for n in proxy_names]

        z8 = z_blend(mats8, w8)
        zp = z_blend(mats_p, pw)

        # global CDF per member then weighted avg (proxy stack)
        cdfs = [fit_cdf(m) for m in mats_p]
        cdf_blend = z_blend([apply_cdf(m, xs) for m, xs in zip(mats_p, cdfs)], pw)

        # pooled rank: CDF from train only for val
        if split == "validation":
            tr_mats = [flat_docs([zn_docs(pk[n][0])[d]
                        for d in range(len(data.load("train")))])
                       for n in proxy_names]
            cdfs_tr = [fit_cdf(m) for m in tr_mats]
            cdf_oos = z_blend([apply_cdf(m, xs) for m, xs in zip(mats_p, cdfs_tr)], pw)
        else:
            cdf_oos = cdf_blend

        rank_doc = per_doc_rank(mats_p, lens)

        if split == "validation":
            results["z_blend8"] = eval_split("z_blend8", z8, y)
            results["z_proxy_tri"] = eval_split("z_proxy_tri", zp, y)
            results["cdf_insplit"] = eval_split("cdf_insplit", cdf_blend, y)
            results["cdf_trainfit"] = eval_split("cdf_trainfit", cdf_oos, y)
            results["per_doc_rank"] = eval_split("per_doc_rank", rank_doc, y)

    report = HERE / "RANK_CDF_REPORT.md"
    best = max(results, key=results.get)
    best_v = results[best]
    write_test = best_v >= WRITE_BAR

    lines = [
        "# Rank / CDF fusion — local experiment B\n",
        f"Val baseline blend8 bar: {VAL_BAR:.4f}\n\n",
        "| method | val TPR@0.1%FPR |\n|---|---|\n",
    ]
    for k, v in sorted(results.items(), key=lambda x: -x[1]):
        lines.append(f"| {k} | {v:.4f} |\n")
    lines.append(f"\nBest: **{best}** = {best_v:.4f}\n")
    lines.append("Proxy stack on val: cond(2)+condfam(1)+plain(1) "
                 "for friend tri geometry.\n")
    if write_test:
        lines.append("Test file written (cleared bar).\n")
    else:
        lines.append("No test file (did not clear bar).\n")
    report.write_text("".join(lines), encoding="utf-8")
    print(f"\nBest val: {best} = {best_v:.4f}  (bar {VAL_BAR})")
    print(f"wrote {report}")

    if write_test:
        te_rows = data.load("test")
        order = [r["document_id"] for r in te_rows]
        files = [
            FRIENDS / "0_4879.jsonl",
            FRIENDS / "0_4763.jsonl",
            FRIENDS / "0_4083.jsonl",
            HERE / "scores_test_hsmm_blend8.jsonl",
        ]
        mats = [load_jsonl(f, order) for f in files if f.exists()]
        w = np.array([2, 1, 1, 2], float)[: len(mats)]
        if best.startswith("cdf"):
            tr_rows = data.load("train")
            tr_mats = [load_jsonl(f, [r["document_id"] for r in tr_rows])
                       for f in files[: len(mats)]]
            cdfs = [fit_cdf(m) for m in tr_mats]
            flat = z_blend([apply_cdf(m, cdfs[i]) for i, m in enumerate(mats)], w)
        elif best == "per_doc_rank":
            lens = [len(r["token_ids"]) for r in te_rows]
            flat = per_doc_rank(mats, lens)
        else:
            zs = [zn(m) for m in mats]
            flat = z_blend(zs, w)
        out = HERE / "scores_test_rank_cdf.jsonl"
        write_jsonl(flat, te_rows, out)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
