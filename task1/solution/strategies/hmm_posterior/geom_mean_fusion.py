#!/usr/bin/env python3
"""Geometric-mean / product-of-experts fusion vs arithmetic z-blend (local only).

Members (tri weights 2:1:1:0 on 4879, 4763, blend8, fable/4083):
  TEST  — friend jsonls + scores_test_hsmm_blend8.jsonl
  VAL   — HSMM /tmp/hsmm_cache proxy stack (joint, cond, blend8, condfam)

Compares arithmetic z-blend to geometric mean in log-domain after mapping
member scores to probabilities via sigmoid(k*z) or min-max to (eps, 1-eps).
Grid: k in {0.5, 1, 2, 4}. Writes scores_test_geom_mean.jsonl only if best
val beats blend8 baseline 0.5110 + 0.003.
"""
from __future__ import annotations

import glob
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOLUTION = os.path.abspath(os.path.join(HERE, "..", ".."))
FRIENDS = os.path.join(HERE, "..", "friends")
sys.path.insert(0, SOLUTION)
from common import data, metric  # noqa: E402

TARGET_FPR = 0.001
VAL_BAR = 0.5110
VAL_MARGIN = 0.003
EPS = 1e-4
K_GRID = (0.5, 1.0, 2.0, 4.0)

MEMBER_KEYS = ("4879", "4763", "b8", "fable")
WEIGHTS = np.array([2.0, 1.0, 1.0, 0.0], float)
ACTIVE = WEIGHTS > 0

# Val proxies: external friends have no val scores; map to HSMM pkls.
VAL_PROXY = {
    "4879": "joint",
    "4763": "cond",
    "b8": "blend8",
    "fable": "condfam",
}
TEST_PATHS = {
    "4879": os.path.join(FRIENDS, "0_4879.jsonl"),
    "4763": os.path.join(FRIENDS, "0_4763.jsonl"),
    "fable": os.path.join(FRIENDS, "0_4083.jsonl"),
    "b8": os.path.join(HERE, "scores_test_hsmm_blend8.jsonl"),
}

B8_NAMES = ["plain", "cond", "joint", "condfam", "flat_A", "flat_B", "flat_M2"]
B8_W = np.array([1, 1, 1, 3, 1, 1, 1], float)


def zn(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / (x.std() + 1e-12)


def zn_list(sl):
    pool = np.concatenate(sl)
    m, s = pool.mean(), pool.std() + 1e-12
    return [zn(x) for x in sl]


def load_jsonl_flat(path, order):
    m = {}
    with open(path) as fh:
        for line in fh:
            d = json.loads(line)
            m[d["document_id"]] = np.asarray(d["scores"], float)
    return np.concatenate([m[did] for did in order])


def load_hsmm_cache():
    out = {}
    for fp in sorted(glob.glob("/tmp/hsmm_cache/*.pkl")):
        name = os.path.basename(fp)[:-4]
        with open(fp, "rb") as fh:
            tr, va, te = pickle.load(fh)
        out[name] = (list(tr), list(va), list(te))
    groups = {}
    for fp in sorted(glob.glob("/tmp/mega15_cache/*.pkl")):
        arch = os.path.basename(fp).rsplit("_", 1)[0]
        with open(fp, "rb") as fh:
            tr, va, te = pickle.load(fh)
        groups.setdefault(arch, []).append((tr, va, te))
    for arch, runs in groups.items():
        agg = []
        for si in range(3):
            docs = [np.mean([run[si][d] for run in runs], axis=0)
                    for d in range(len(runs[0][si]))]
            agg.append(docs)
        out["flat_" + arch] = tuple(agg)
    return out


def blend8_split(M, split_i):
    w = B8_W / B8_W.sum()
    n_docs = len(M["plain"][split_i])
    out = []
    for d in range(n_docs):
        doc = sum(wi * M[nm][split_i][d] for wi, nm in zip(w, B8_NAMES))
        out.append(np.asarray(doc, float))
    return out


def val_member_vectors(M, split_i):
    vecs = {}
    for key in MEMBER_KEYS:
        proxy = VAL_PROXY[key]
        if proxy == "blend8":
            docs = blend8_split(M, split_i)
        else:
            docs = M[proxy][split_i]
        vecs[key] = np.concatenate(docs)
    return vecs


def test_member_vectors(order):
    vecs = {}
    for key in MEMBER_KEYS:
        vecs[key] = load_jsonl_flat(TEST_PATHS[key], order)
    return vecs


def stack_active(vecs):
    keys = [MEMBER_KEYS[i] for i in range(len(MEMBER_KEYS)) if ACTIVE[i]]
    w = WEIGHTS[ACTIVE]
    w = w / w.sum()
    mats = [vecs[k] for k in keys]
    return keys, w, mats


def arith_z_blend(mats, w):
    zs = [zn(m) for m in mats]
    return sum(wi * zi for wi, zi in zip(w, zs))


def sigmoid_probs(mats, k):
    zs = [zn(m) for m in mats]
    return [1.0 / (1.0 + np.exp(-k * z)) for z in zs]


def minmax_probs(mats, eps=EPS):
    out = []
    for m in mats:
        lo, hi = m.min(), m.max()
        p = (m - lo) / (hi - lo + 1e-12)
        out.append(eps + (1 - 2 * eps) * p)
    return out


def geom_log_blend(probs, w):
    w = np.asarray(w, float)
    w = w / w.sum()
    log_p = sum(wi * np.log(np.clip(pi, EPS, 1 - EPS)) for wi, pi in zip(w, probs))
    return np.exp(log_p)


def to_unit01(scores):
    lo, hi = scores.min(), scores.max()
    return (scores - lo) / (hi - lo + 1e-12)


def write_jsonl(flat, rows, out_fp):
    flat01 = to_unit01(flat)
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
    t0 = time.time()
    va_rows = data.load("validation")
    te_rows = data.load("test")
    order = [r["document_id"] for r in te_rows]
    y_va = np.concatenate([np.asarray(r["labels"], int) for r in va_rows])

    print("loading HSMM cache (val proxies) ...")
    M = load_hsmm_cache()
    for nm in B8_NAMES:
        if nm not in M:
            raise SystemExit(f"missing blend8 member {nm} in /tmp/hsmm_cache")
    for key, proxy in VAL_PROXY.items():
        if proxy != "blend8" and proxy not in M:
            raise SystemExit(f"missing val proxy {proxy} for {key}")

    val_vecs = val_member_vectors(M, 1)
    test_vecs = test_member_vectors(order)
    _, w_act, val_mats = stack_active(val_vecs)
    _, _, test_mats = stack_active(test_vecs)

    # blend8-only baseline on val (sanity)
    b8_val = np.concatenate(blend8_split(M, 1))
    v_b8 = metric.tpr_at_fpr(b8_val, y_va, TARGET_FPR)
    print(f"blend8 val sanity: {v_b8:.4f} (expect ~{VAL_BAR:.4f})")

    results = []

    arith_val = arith_z_blend(val_mats, w_act)
    arith_test = arith_z_blend(test_mats, w_act)
    v_arith = metric.tpr_at_fpr(arith_val, y_va, TARGET_FPR)
    results.append(("arith_z_tri", v_arith, None, arith_test))

    for k in K_GRID:
        probs_v = sigmoid_probs(val_mats, k)
        probs_t = sigmoid_probs(test_mats, k)
        fused_v = geom_log_blend(probs_v, w_act)
        fused_t = geom_log_blend(probs_t, w_act)
        v = metric.tpr_at_fpr(fused_v, y_va, TARGET_FPR)
        results.append((f"geom_sigmoid_k{k:g}", v, k, fused_t))

    probs_v = minmax_probs(val_mats)
    probs_t = minmax_probs(test_mats)
    fused_v = geom_log_blend(probs_v, w_act)
    fused_t = geom_log_blend(probs_t, w_act)
    v_mm = metric.tpr_at_fpr(fused_v, y_va, TARGET_FPR)
    results.append(("geom_minmax", v_mm, None, fused_t))

    results.sort(key=lambda r: -r[1])
    best_name, best_val, best_k, best_test = results[0]

    print("\n=== val TPR@0.1%FPR (tri 2:1:1 proxies) ===")
    print(f"{'method':22s} {'val':>8s}  vs arith  vs b8+0.003")
    for name, v, _k, _ in sorted(results, key=lambda r: -r[1]):
        print(f"{name:22s} {v:8.4f}  {v - v_arith:+7.4f}  {v - (VAL_BAR + VAL_MARGIN):+7.4f}")
    print(f"\narithmetic tri val: {v_arith:.4f}")
    print(f"best geom: {best_name} val {best_val:.4f} "
          f"(delta vs arith {best_val - v_arith:+.4f})")

    wrote = None
    if best_val >= VAL_BAR + VAL_MARGIN:
        out = os.path.join(HERE, "scores_test_geom_mean.jsonl")
        write_jsonl(best_test, te_rows, out)
        wrote = out
        print(f"\nWrote {out} ({best_name})")
    else:
        print(f"\nNo test file (best val {best_val:.4f} < {VAL_BAR + VAL_MARGIN:.4f})")

    elapsed = time.time() - t0
    print(f"runtime {elapsed:.1f}s")

    report_path = os.path.join(HERE, "GEOM_MEAN_REPORT.md")
    with open(report_path, "w") as fh:
        fh.write(_report(v_b8, v_arith, results, best_name, best_val, best_k, wrote, elapsed))
    print(f"wrote {report_path}")


def _report(v_b8, v_arith, results, best_name, best_val, best_k, wrote, elapsed):
    lines = [
        "# Geometric mean / product-of-experts fusion — local experiment\n",
        "Compare geometric-mean fusion vs arithmetic z-blend on the same tri members",
        "(weights 2:1:1:0 on 4879, 4763, blend8, fable). **Not submitted.**\n",
        "## Setup\n",
        "| slot | TEST file | VAL proxy (HSMM pkl) | weight |",
        "|---|---|---|---|",
        f"| 4879 | `0_4879.jsonl` | `{VAL_PROXY['4879']}` | 2 |",
        f"| 4763 | `0_4763.jsonl` | `{VAL_PROXY['4763']}` | 1 |",
        f"| b8 | `scores_test_hsmm_blend8.jsonl` | blend8 composite | 1 |",
        f"| fable | `0_4083.jsonl` | `{VAL_PROXY['fable']}` | 0 |",
        "",
        "Geometric mean: map each active member to probability via",
        "`sigmoid(k*z)` (k grid) or min-max to `(ε, 1-ε)`, then",
        "`exp(Σ w_i log p_i / Σ w_i)` (log-domain, numerically stable).",
        "Arithmetic baseline: z-normalize each member, weighted sum (same weights).\n",
        f"blend8-only val sanity: **{v_b8:.4f}** (reference bar {VAL_BAR:.4f}).",
        f"Gate for test file: val ≥ {VAL_BAR + VAL_MARGIN:.4f}.\n",
        "## Results (val TPR @ 0.1% FPR)\n",
        "| method | val | Δ vs arith tri | Δ vs b8+0.003 |",
        "|---|---|---|---|",
    ]
    for name, v, _k, _ in sorted(results, key=lambda r: -r[1]):
        lines.append(f"| {name} | {v:.4f} | {v - v_arith:+.4f} | {v - (VAL_BAR + VAL_MARGIN):+.4f} |")
    lines.extend([
        "",
        f"**Arithmetic tri val:** {v_arith:.4f}",
        f"**Best geometric:** {best_name} val **{best_val:.4f}** "
        f"(Δ vs arith {best_val - v_arith:+.4f}, Δ vs b8 {best_val - v_b8:+.4f}).",
        "",
        "## Verdict\n",
    ])
    if best_val > v_arith + 1e-6:
        lines.append(f"Geometric fusion ({best_name}) **beats** arithmetic tri on val.")
    elif best_val + 1e-6 < v_arith:
        lines.append(f"Geometric fusion **underperforms** arithmetic tri "
                     f"({best_val:.4f} vs {v_arith:.4f}).")
    else:
        lines.append("Geometric and arithmetic tri are tied on val.")
    if wrote:
        lines.append(f"\nTest file written: `{os.path.basename(wrote)}` "
                      f"({best_name}).")
    else:
        lines.append("\nNo test file written (val gate not cleared).")
    lines.append(f"\nRuntime: {elapsed:.1f}s.")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
