#!/usr/bin/env python3
"""Experiment A: residual + max-fusion alternatives to fixed z-weight
averaging, tested on the 0.4881-public "friend stack" (tri791 = 2*z(4879) +
z(4763) + z(blend8)).

We have NO labels for the real friend jsonls (0_4879/0_4763 are TEST-only
submission dumps), so all train/val gating uses a PROXY tri built entirely
from labeled HSMM pkls (/tmp/hsmm_cache/*.pkl):

    proxy "4879" (top friend, w2)  -> condfam   (strongest solo pkl channel,
                                                   val 0.5008 alone per RUNLOG)
    proxy "4763" (2nd friend, w1)  -> cond       (a different solo pkl channel)
    "blend8"     (w1, unchanged)   -> blend8 = {plain,cond,joint,condfam*3,
                                                  flat_A,flat_B,flat_M2} (the
                                                  real, exact blend8 recipe)

    proxy_tri = 2*z(condfam) + z(cond) + z(blend8)   (structurally identical
    2:1:1 weighting to the real tri791 recipe, just with proxy members
    standing in for the two friend files we can't score on labeled data.)

Baseline: fixed blend8 val = 0.5110 (train 0.5027), from DYNAMIC_BLEND_REPORT.md.
Gate for "beats blend8": val >= 0.5110 + 0.003 = 0.5140 on the proxy stack.

If (and only if) a variant clears that bar, the exact same recipe (same
alphas / temperatures / thresholds) is re-applied to the REAL friend TEST
jsonls (0_4879, 0_4763, blend8 test) to produce
scores_test_residual_max.jsonl. Otherwise no test file is written.
"""
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOLUTION = os.path.abspath(os.path.join(HERE, "..", ".."))
FRIENDS = os.path.join(SOLUTION, "strategies", "friends")
sys.path.insert(0, SOLUTION)
from common import data, metric  # noqa: E402

CACHE = "/tmp/hsmm_cache"
MEGA15 = "/tmp/mega15_cache"
GATE = 0.003
B8_VAL_BASELINE = 0.5110
B8_TRAIN_BASELINE = 0.5027


# --------------------------------------------------------------------------
# proxy (labeled train/val/test) member loading -- exact blend8 recipe
# --------------------------------------------------------------------------
def zn_list(sl):
    pool = np.concatenate(sl)
    m, s = pool.mean(), pool.std() + 1e-12
    return [(np.asarray(x, float) - m) / s for x in sl]


def load_pkl_members():
    names = ["plain", "cond", "joint", "condfam"]
    out = {}
    for n in names:
        with open(f"{CACHE}/{n}.pkl", "rb") as fh:
            tr, va, te = pickle.load(fh)
        out[n] = (zn_list(tr), zn_list(va), zn_list(te))
    return out


def load_flat_arch_members():
    import glob
    groups = {}
    for fp in sorted(glob.glob(f"{MEGA15}/*.pkl")):
        arch = os.path.basename(fp).rsplit("_", 1)[0]
        with open(fp, "rb") as fh:
            tr, va, te = pickle.load(fh)
        groups.setdefault(arch, []).append((tr, va, te))
    out = {}
    for arch, runs in groups.items():
        zs = [tuple(zn_list(x) for x in run) for run in runs]
        agg = []
        for split_i in range(3):
            docs = [np.mean([z[split_i][d] for z in zs], axis=0)
                    for d in range(len(zs[0][split_i]))]
            agg.append(zn_list(docs))
        out["flat_" + arch] = tuple(agg)
    return out


def stack_flat(members, names, weights, split_i):
    w = np.asarray(weights, float)
    w = w / w.sum()
    n_docs = len(members[names[0]][split_i])
    per_doc = [sum(wi * members[nm][split_i][d] for wi, nm in zip(w, names))
               for d in range(n_docs)]
    return np.concatenate(per_doc), per_doc


def tpr_flat(flat, rows):
    y = np.concatenate([np.asarray(r["labels"], int) for r in rows])
    return metric.tpr_at_fpr(flat, y, 0.001)


B8_NAMES = ["plain", "cond", "joint", "condfam", "flat_A", "flat_B", "flat_M2"]
B8_W = [1, 1, 1, 3, 1, 1, 1]


def build_proxy_members(M, tr_rows, va_rows):
    """Returns dict split_i(0=train,1=val,2=test) -> {condfam, cond, blend8}
    flat z-arrays (each independently z-scored over its own split's pool,
    matching blend12.py convention)."""
    out = {0: {}, 1: {}, 2: {}}
    for split_i in range(3):
        flat_condfam = np.concatenate(M["condfam"][split_i])
        flat_cond = np.concatenate(M["cond"][split_i])
        flat_b8, _ = stack_flat(M, B8_NAMES, B8_W, split_i)
        out[split_i]["condfam"] = flat_condfam
        out[split_i]["cond"] = flat_cond
        out[split_i]["blend8"] = flat_b8
    # sanity check: reproduce known blend8 baseline
    t = tpr_flat(out[0]["blend8"], tr_rows)
    v = tpr_flat(out[1]["blend8"], va_rows)
    print(f"[sanity] blend8 reproduced: train {t:.4f} val {v:.4f} "
          f"(expected ~{B8_TRAIN_BASELINE:.4f}/{B8_VAL_BASELINE:.4f})")
    return out


def proxy_tri(P, split_i):
    return 2 * P[split_i]["condfam"] + P[split_i]["cond"] + P[split_i]["blend8"]


def threshold_at_fpr(scores, labels, target_fpr=0.001):
    """Score threshold s.t. FPR <= target_fpr (largest such threshold)."""
    s = np.asarray(scores, float)
    y = np.asarray(labels, int)
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    N = int((y == 0).sum())
    fp = np.cumsum(y == 0)
    last_of_group = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    fpr = fp[last_of_group] / N
    ok = fpr <= target_fpr
    if not ok.any():
        return float(s.max()) + 1.0  # nothing passes -> empty span
    idx = last_of_group[ok][np.argmax(fpr[ok])]  # loosest threshold still <= target
    return float(s[idx])


# --------------------------------------------------------------------------
# fusion variants (all operate on flat z-arrays, same length as tri)
# --------------------------------------------------------------------------
def v_residual(tri, cond4763, alpha):
    return tri + alpha * (cond4763 - tri)


def v_max(*arrs):
    return np.maximum.reduce(arrs)


def _lse(A):
    """log-sum-exp (mean, not sum, so it reduces to plain mean at high temp)."""
    m = A.max(axis=0)
    return m + np.log(np.mean(np.exp(A - m), axis=0))


def v_softmax(temp, *arrs):
    A = np.stack(arrs, axis=0)
    return temp * _lse(A / temp)


def v_conditional_residual(tri, cond4763, alpha):
    mask = cond4763 > tri
    out = tri.copy()
    out[mask] = tri[mask] + alpha * (cond4763[mask] - tri[mask])
    return out


def v_span_gated_max(tri, others_max, gate_mask):
    out = tri.copy()
    out[gate_mask] = others_max[gate_mask]
    return out


def minmax01(flat):
    lo, hi = flat.min(), flat.max()
    return (flat - lo) / (hi - lo + 1e-12)


def write_test_jsonl(flat, te_rows, out_fp):
    flat01 = minmax01(flat)
    i = 0
    with open(out_fp, "w") as fh:
        for r in te_rows:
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
    y_tr = np.concatenate([np.asarray(r["labels"], int) for r in tr_rows])
    y_va = np.concatenate([np.asarray(r["labels"], int) for r in va_rows])

    M = load_pkl_members()
    M.update(load_flat_arch_members())
    P = build_proxy_members(M, tr_rows, va_rows)

    tri_tr, tri_va = proxy_tri(P, 0), proxy_tri(P, 1)
    c63_tr, c63_va = P[0]["cond"], P[1]["cond"]  # "4763"-proxy
    b8_tr, b8_va = P[0]["blend8"], P[1]["blend8"]
    cf_tr, cf_va = P[0]["condfam"], P[1]["condfam"]  # "4879"-proxy

    results = []  # (tag, train, val, notes)

    def rec(tag, tr_flat, va_flat, notes):
        t = tpr_flat(tr_flat, tr_rows)
        v = tpr_flat(va_flat, va_rows)
        results.append((tag, t, v, notes))
        print(f"{tag:34s} train {t:.4f}  val {v:.4f}   {notes}")

    print("=" * 70)
    print("PROXY channels (labeled train/val) -- gating experiments")
    print("=" * 70)
    rec("0_baseline_blend8", b8_tr, b8_va, "fixed blend8, reference")
    rec("0_proxy_tri (2:1:1)", tri_tr, tri_va,
        "2*condfam + cond + blend8 == structural analog of real tri791")

    print("\n--- 1. residual patch: tri + alpha*(4763proxy - tri) ---")
    best_resid = None
    for alpha in (0.25, 0.5, 1, 2, 3):
        tr_f = v_residual(tri_tr, c63_tr, alpha)
        va_f = v_residual(tri_va, c63_va, alpha)
        tag = f"1_residual_a{alpha}"
        rec(tag, tr_f, va_f, f"alpha={alpha}")
        v = tpr_flat(va_f, va_rows)
        if best_resid is None or v > best_resid[1]:
            best_resid = (alpha, v)
    print(f"  best residual alpha={best_resid[0]} val={best_resid[1]:.4f}")

    print("\n--- 2. per-token max / soft-max (4 proxy members) ---")
    others = ["cond", "joint", "condfam"]  # 4th "fable"-like member: joint
    hard_max_tr = v_max(tri_tr, c63_tr, b8_tr, cf_tr)
    hard_max_va = v_max(tri_va, c63_va, b8_va, cf_va)
    rec("2_hardmax_tri_cond_b8_condfam", hard_max_tr, hard_max_va,
        "max(tri, cond, blend8, condfam)")
    best_soft = None
    for temp in (0.25, 0.5, 1.0, 2.0, 4.0):
        tr_f = v_softmax(temp, tri_tr, c63_tr, b8_tr, cf_tr)
        va_f = v_softmax(temp, tri_va, c63_va, b8_va, cf_va)
        tag = f"2_softmax_T{temp}"
        rec(tag, tr_f, va_f, f"logsumexp temp={temp}")
        v = tpr_flat(va_f, va_rows)
        if best_soft is None or v > best_soft[1]:
            best_soft = (temp, v)
    print(f"  best softmax temp={best_soft[0]} val={best_soft[1]:.4f}")

    print("\n--- 3. conditional residual: apply only where 4763proxy > tri ---")
    best_cond = None
    for alpha in (0.25, 0.5, 1, 2, 3):
        tr_f = v_conditional_residual(tri_tr, c63_tr, alpha)
        va_f = v_conditional_residual(tri_va, c63_va, alpha)
        tag = f"3_condresid_a{alpha}"
        rec(tag, tr_f, va_f, f"alpha={alpha}, mask=(4763proxy>tri)")
        v = tpr_flat(va_f, va_rows)
        if best_cond is None or v > best_cond[1]:
            best_cond = (alpha, v)
    print(f"  best conditional-residual alpha={best_cond[0]} val={best_cond[1]:.4f}")

    print("\n--- 4. span/token-gated max: inside baseline-predicted wm tokens"
          " (train FPR=0.1% threshold on blend8) use max, else tri ---")
    thresh = threshold_at_fpr(b8_tr, y_tr, 0.001)
    gate_tr = b8_tr >= thresh
    gate_va = b8_va >= thresh
    print(f"  blend8 train threshold @ FPR<=0.1%: {thresh:.4f} "
          f"({gate_tr.sum()}/{len(gate_tr)} train tokens gated, "
          f"{gate_va.sum()}/{len(gate_va)} val tokens gated)")
    others_max_tr = v_max(c63_tr, b8_tr, cf_tr)
    others_max_va = v_max(c63_va, b8_va, cf_va)
    tr_f = v_span_gated_max(tri_tr, others_max_tr, gate_tr)
    va_f = v_span_gated_max(tri_va, others_max_va, gate_va)
    rec("4_span_gated_max", tr_f, va_f,
        f"thresh={thresh:.4f}, gated tr={gate_tr.sum()} va={gate_va.sum()}")

    print("\n" + "=" * 70)
    b8_val = [r for r in results if r[0] == "0_baseline_blend8"][0][2]
    best = max(results, key=lambda r: r[2])
    print(f"BEST overall: {best[0]}  train {best[1]:.4f}  val {best[2]:.4f}  "
          f"({best[3]})")
    print(f"blend8 val baseline: {b8_val:.4f}  gate (+{GATE}): "
          f"{b8_val + GATE:.4f}")

    write_report(results, best, b8_val, thresh)

    if best[2] >= b8_val + GATE and best[0] not in (
            "0_baseline_blend8", "0_proxy_tri (2:1:1)"):
        print(f"\nGATE CLEARED by {best[0]} "
              f"(val {best[2]:.4f} >= {b8_val + GATE:.4f}) "
              "-> applying recipe to REAL friend test files")
        apply_to_real_test(best, te_rows, thresh)
    else:
        print("\nGATE NOT CLEARED -> no scores_test_residual_max.jsonl written")


def apply_to_real_test(best, te_rows, thresh):
    """Re-run the winning recipe on the REAL friend test jsonls (0_4879,
    0_4763, blend8-test), which have no labels -- recipe params (alpha,
    temp, threshold) are carried over unchanged from the proxy fit."""
    def load_jsonl_flat(fp, order):
        m = {}
        with open(fp) as fh:
            for line in fh:
                d = json.loads(line)
                m[d["document_id"]] = np.asarray(d["scores"], float)
        return np.concatenate([m[did] for did in order])

    def zn(x):
        return (x - x.mean()) / (x.std() + 1e-12)

    order = [r["document_id"] for r in te_rows]
    f4879 = zn(load_jsonl_flat(os.path.join(FRIENDS, "0_4879.jsonl"), order))
    f4763 = zn(load_jsonl_flat(os.path.join(FRIENDS, "0_4763.jsonl"), order))
    fb8 = zn(load_jsonl_flat(
        os.path.join(HERE, "scores_test_hsmm_blend8.jsonl"), order))
    real_tri = 2 * f4879 + f4763 + fb8

    tag = best[0]
    if tag.startswith("1_residual_a"):
        alpha = float(tag.split("_a")[-1])
        out = v_residual(real_tri, f4763, alpha)
    elif tag == "2_hardmax_tri_cond_b8_condfam":
        out = v_max(real_tri, f4763, fb8, f4879)
    elif tag.startswith("2_softmax_T"):
        temp = float(tag.split("_T")[-1])
        out = v_softmax(temp, real_tri, f4763, fb8, f4879)
    elif tag.startswith("3_condresid_a"):
        alpha = float(tag.split("_a")[-1])
        out = v_conditional_residual(real_tri, f4763, alpha)
    elif tag == "4_span_gated_max":
        gate = fb8 >= thresh
        others_max = v_max(f4763, fb8, f4879)
        out = v_span_gated_max(real_tri, others_max, gate)
    else:
        print(f"unrecognized winning tag {tag}, not writing test file")
        return

    out_fp = os.path.join(HERE, "scores_test_residual_max.jsonl")
    write_test_jsonl(out, te_rows, out_fp)
    print(f"wrote {out_fp}")


def write_report(results, best, b8_val, thresh):
    lines = []
    lines.append("# Residual + max-fusion report (Experiment A)\n")
    lines.append(
        "LOCAL experiment only, not submitted. Real friend jsonls "
        "(`0_4879.jsonl`, `0_4763.jsonl`) are TEST-only with no labels, so "
        "all train/val gating below uses a **proxy tri** built from labeled "
        "HSMM pkls: `proxy_tri = 2*z(condfam) + z(cond) + z(blend8)`, "
        "structurally matching the real `tri791 = 2*z(4879)+z(4763)+z(blend8)` "
        "recipe (condfam stands in for 4879, cond stands in for 4763, "
        "blend8 is the exact real recipe `{plain,cond,joint,condfam*3,"
        "flat_A,flat_B,flat_M2}`).\n")
    lines.append(f"\nBaseline fixed blend8 (pkl): train "
                 f"{B8_TRAIN_BASELINE:.4f}  val {B8_VAL_BASELINE:.4f}. "
                 f"Gate: val >= {B8_VAL_BASELINE + GATE:.4f} "
                 f"(+{GATE}) to write a test file.\n")
    lines.append(f"\nblend8 threshold @ train FPR<=0.1% (used for variant 4): "
                 f"{thresh:.4f}\n")
    lines.append("\n## All variants (proxy train/val)\n")
    lines.append("| variant | train TPR@0.1%FPR | val TPR@0.1%FPR | notes |")
    lines.append("|---|---|---|---|")
    for tag, t, v, notes in results:
        lines.append(f"| `{tag}` | {t:.4f} | {v:.4f} | {notes} |")
    lines.append(f"\n**Best**: `{best[0]}` train {best[1]:.4f} val "
                 f"{best[2]:.4f} ({best[3]})\n")
    cleared = best[2] >= b8_val + GATE and best[0] not in (
        "0_baseline_blend8", "0_proxy_tri (2:1:1)")
    lines.append(f"\n## Verdict\n")
    if cleared:
        lines.append(
            f"**GATE CLEARED**: `{best[0]}` beats blend8 val "
            f"({B8_VAL_BASELINE:.4f}) by "
            f"{best[2] - B8_VAL_BASELINE:.4f} (>= {GATE} threshold) on the "
            "proxy stack. Recipe re-applied unchanged (same alpha/temp/"
            "threshold) to the REAL friend test files -> "
            "`scores_test_residual_max.jsonl` written. NOTE: this is a "
            "proxy-validated recipe transferred blind to the real test-only "
            "friend files (no labels exist there to re-validate) -- treat "
            "as exploratory, verify with a human/leaderboard check before "
            "trusting it over tri791 (0.4881 public).")
    else:
        lines.append(
            f"**GATE NOT CLEARED**: best variant `{best[0]}` (val "
            f"{best[2]:.4f}) does not beat blend8 val "
            f"({B8_VAL_BASELINE:.4f}) by the required {GATE} margin "
            f"(needs >= {B8_VAL_BASELINE + GATE:.4f}). No test file written. "
            "Recommendation: keep `tri791`/`mega_tri791.jsonl` (public "
            "0.4881) as the submitted friend-stack blend; these hacky fusion "
            "alternatives (residual, max, soft-max, conditional residual, "
            "span-gated max) do not out-perform plain fixed z-weight "
            "averaging on the (proxy) validation signal.")
    lines.append("")
    with open(os.path.join(HERE, "RESIDUAL_MAX_REPORT.md"), "w") as fh:
        fh.write("\n".join(lines))
    print(f"\nwrote {os.path.join(HERE, 'RESIDUAL_MAX_REPORT.md')}")


if __name__ == "__main__":
    main()
