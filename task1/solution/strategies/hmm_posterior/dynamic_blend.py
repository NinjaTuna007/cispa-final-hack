#!/usr/bin/env python3
"""dynamic_blend: per-token-family routing instead of one fixed z-blend.

Idea: use a baseline blend (blend8-style) to bucket tokens into watermark
"families" {clean, gumbel, textseal, kgw, unigram, unknown}, then let each
family pick its OWN best member/weight combo from the healthy member pool
(same pool as blend13) instead of every token sharing one global weight
vector. Two family-tagging approaches are tried:

  A) span-family (exact on TRAIN via labels + assign_family on labeled
     spans; val/test tags are PREDICTED from the blend8 baseline thresholded
     at a TRAIN-only FPR=0.1% operating point -- never touch val/test labels
     -- then assign_family on the predicted span using HSMM channel obs).
  B) per-token soft/hard tagging: no span aggregation, single-token channel
     evidence (u_g, u_t, kgw bit, unigram bit) -> argmax "surprise" per
     token. Noisier but needs no span prediction on test.

Weights per family are fit by greedy coordinate ascent over a small
candidate set (single members from the pool + a couple of known-good pairs),
selecting on TRAIN pooled TPR@0.1%FPR, one family at a time, 2 rounds. This
keeps the search cheap and avoids overfitting the ~180 labeled docs with a
full per-family weight-vector optimizer.
"""
import glob
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOLUTION = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, SOLUTION)
sys.path.insert(0, HERE)
from common import data, metric  # noqa: E402
import run as hsmm_run  # noqa: E402  (assign_family, spans_of, load_split)

POOL = ["plain", "cond", "joint", "condfam", "condrank", "condsig",
        "m3", "cond_fa10", "cond_fa20", "cond_em05", "condmar",
        "flat_A", "flat_B", "flat_M2"]
FAMILIES = ["clean", "gumbel", "textseal", "kgw", "unigram", "unknown"]
WM_FAMILIES = ["gumbel", "textseal", "kgw", "unigram", "unknown"]  # route these + clean
VAL_BAR_BLEND13 = 0.5153
TARGET_FPR = 0.001


# --------------------------------------------------------------------------- #
#  Member pool loading (identical to blend13)
# --------------------------------------------------------------------------- #
def zn(sl):
    pool = np.concatenate(sl)
    m, s = pool.mean(), pool.std() + 1e-12
    return [(np.asarray(x, float) - m) / s for x in sl]


def load_all():
    out = {}
    for m in POOL:
        fp = f"/tmp/hsmm_cache/{m}.pkl"
        if os.path.exists(fp):
            with open(fp, "rb") as fh:
                tr, va, te = pickle.load(fh)
            out[m] = (zn(tr), zn(va), zn(te))
    groups = {}
    for fp in sorted(glob.glob("/tmp/mega15_cache/*.pkl")):
        arch = os.path.basename(fp).rsplit("_", 1)[0]
        with open(fp, "rb") as fh:
            tr, va, te = pickle.load(fh)
        groups.setdefault(arch, []).append((tr, va, te))
    for arch, runs in groups.items():
        zs = [tuple(zn(x) for x in run_) for run_ in runs]
        agg = []
        for si in range(3):
            docs = [np.mean([z[si][d] for z in zs], axis=0)
                    for d in range(len(zs[0][si]))]
            agg.append(zn(docs))
        out["flat_" + arch] = tuple(agg)
    return out


def stack(M, names, split_i):
    return np.stack([np.concatenate(M[nm][split_i]) for nm in names])


# --------------------------------------------------------------------------- #
#  Approach A: span-family tagging
# --------------------------------------------------------------------------- #
def tags_from_labels(rows, obs_list):
    """Exact family tags on labeled data via assign_family on true spans."""
    tags = []
    for r, obs in zip(rows, obs_list):
        y = np.asarray(r["labels"], int)
        t = np.zeros(len(y), dtype=np.int64)
        for (i, j) in hsmm_run.spans_of(y):
            fam = hsmm_run.assign_family(obs, i, j)
            t[i:j] = FAMILIES.index(fam)
        tags.append(t)
    return tags


def fpr_threshold(scores, labels, target_fpr):
    s = np.asarray(scores, float)
    y = np.asarray(labels, int)
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    N = int((y == 0).sum())
    fp = np.cumsum(y == 0)
    ok = np.nonzero(fp <= max(1, int(target_fpr * N)))[0]
    return s[ok[-1]] if len(ok) else s[0]


def tags_from_predicted_spans(obs_list, base_scores_docs, thresh):
    """Approach A on test: threshold the baseline blend, take contiguous
    predicted-positive runs as pseudo-spans, assign_family per pseudo-span."""
    tags = []
    for obs, sc in zip(obs_list, base_scores_docs):
        pred = (np.asarray(sc) >= thresh).astype(int)
        t = np.zeros(len(pred), dtype=np.int64)
        for (i, j) in hsmm_run.spans_of(pred):
            fam = hsmm_run.assign_family(obs, i, j)
            t[i:j] = FAMILIES.index(fam)
        tags.append(t)
    return tags


# --------------------------------------------------------------------------- #
#  Approach B: per-token soft/hard tagging, no span aggregation
# --------------------------------------------------------------------------- #
def tags_from_tokens(obs_list):
    """Single-token 'surprise' per channel; argmax family if any channel is
    clearly non-null, else clean. No labels needed -> usable on train/val/test
    identically."""
    tags = []
    for obs in obs_list:
        n = obs["n"]
        surp = np.zeros((n, 4))  # gumbel, textseal, kgw, unigram
        m = obs["m_g"]
        surp[m, 0] = obs["u_g"][m]                      # null U(0,1), wm -> near 1
        m = obs["m_t"]
        surp[m, 1] = obs["u_t"][m]
        k = obs["keep_k"]
        surp[k, 2] = np.where(obs["g"][k] == 1, 0.75, 0.25)  # null 0.25 green rate
        ku = obs["keep_u"]
        surp[ku, 3] = np.where(obs["uni"][ku] == 1, 0.82, 0.18)  # null ~0.5
        valid = np.zeros((n, 4), dtype=bool)
        valid[:, 0] = m if False else obs["m_g"]
        valid[:, 1] = obs["m_t"]
        valid[:, 2] = obs["keep_k"]
        valid[:, 3] = obs["keep_u"]
        best_ch = np.argmax(surp, axis=1)
        best_val = surp[np.arange(n), best_ch]
        any_valid = valid.any(axis=1)
        t = np.zeros(n, dtype=np.int64)  # default clean
        hit = any_valid & (best_val >= 0.75)
        for ci, fam in enumerate(["gumbel", "textseal", "kgw", "unigram"]):
            sel = hit & (best_ch == ci) & valid[:, ci]
            t[sel] = FAMILIES.index(fam)
        tags.append(t)
    return tags


# --------------------------------------------------------------------------- #
#  Weight search
# --------------------------------------------------------------------------- #
def candidate_vectors(names):
    idx = {n: i for i, n in enumerate(names)}
    cands = {}
    for n in names:
        w = np.zeros(len(names))
        w[idx[n]] = 1.0
        cands[n] = w
    # a couple of known-good pairs from RUNLOG (b8-ish, condrank pair)
    def mk(pairs):
        w = np.zeros(len(names))
        for n, c in pairs:
            if n in idx:
                w[idx[n]] += c
        return w
    if "condfam" in idx and "cond" in idx:
        cands["condfam+cond"] = mk([("condfam", 3), ("cond", 1)])
    if "condrank" in idx and "condfam" in idx:
        cands["condrank+condfam"] = mk([("condrank", 2), ("condfam", 3)])
    if "flat_A" in idx and "flat_B" in idx and "flat_M2" in idx:
        cands["flatABM"] = mk([("flat_A", 1), ("flat_B", 1), ("flat_M2", 1)])
    return cands


def compose(base, S, tags_concat, family_weights):
    out = base.copy()
    for fam, w in family_weights.items():
        idx = FAMILIES.index(fam)
        mask = tags_concat == idx
        if mask.any():
            out[mask] = (w @ S)[mask]
    return out


def greedy_fit(names, S_tr, S_va, y_tr, y_va, tags_tr, tags_va, base_tr, base_va,
                families_to_route, rounds=2):
    cands = candidate_vectors(names)
    fam_w = {}

    def score(vec_dict):
        c_tr = compose(base_tr, S_tr, tags_tr, vec_dict)
        c_va = compose(base_va, S_va, tags_va, vec_dict)
        return metric.tpr_at_fpr(c_tr, y_tr, TARGET_FPR), metric.tpr_at_fpr(c_va, y_va, TARGET_FPR)

    cur_t, cur_v = score(fam_w)
    for rnd in range(rounds):
        improved = False
        for fam in families_to_route:
            fam_mask_n = int((tags_tr == FAMILIES.index(fam)).sum())
            if fam_mask_n < 20:
                continue  # too few tokens to trust a family-specific choice
            best_name, best_vec, best_t = None, None, cur_t
            for name, vec in cands.items():
                trial = dict(fam_w)
                trial[fam] = vec
                t, _ = score(trial)
                if t > best_t + 1e-9:
                    best_t, best_name, best_vec = t, name, vec
            if best_name is not None:
                fam_w[fam] = best_vec
                t, v = score(fam_w)
                print(f"  round {rnd} family={fam:9s} -> {best_name:20s} train {t:.4f} val {v:.4f} (n={fam_mask_n})")
                cur_t, cur_v = t, v
                improved = True
        if not improved:
            break
    return fam_w, cur_t, cur_v


def blend8_weights(names):
    idx = {n: i for i, n in enumerate(names)}
    w = np.zeros(len(names))
    for n, c in (("plain", 1), ("cond", 1), ("joint", 1), ("condfam", 3),
                 ("flat_A", 1), ("flat_B", 1), ("flat_M2", 1)):
        if n in idx:
            w[idx[n]] = c
    return w / w.sum()


def main():
    print("loading rows + HSMM channel observations ...")
    tr_rows, tr_obs = hsmm_run.load_split("train")
    va_rows, va_obs = hsmm_run.load_split("validation")
    te_rows, te_obs = hsmm_run.load_split("test")
    y_tr = np.concatenate([np.asarray(r["labels"], int) for r in tr_rows])
    y_va = np.concatenate([np.asarray(r["labels"], int) for r in va_rows])

    print("loading member pool ...")
    M = load_all()
    names = [n for n in POOL if n in M]
    print("pool:", names)
    S_tr = stack(M, names, 0)
    S_va = stack(M, names, 1)
    S_te = stack(M, names, 2)

    w8 = blend8_weights(names)
    base_tr = w8 @ S_tr
    base_va = w8 @ S_va
    base_te = w8 @ S_te
    t8 = metric.tpr_at_fpr(base_tr, y_tr, TARGET_FPR)
    v8 = metric.tpr_at_fpr(base_va, y_va, TARGET_FPR)

    # uniform z-avg baseline
    wu = np.ones(len(names)) / len(names)
    tu = metric.tpr_at_fpr(wu @ S_tr, y_tr, TARGET_FPR)
    vu = metric.tpr_at_fpr(wu @ S_va, y_va, TARGET_FPR)

    # best single member
    singles = []
    for i, n in enumerate(names):
        t = metric.tpr_at_fpr(S_tr[i], y_tr, TARGET_FPR)
        v = metric.tpr_at_fpr(S_va[i], y_va, TARGET_FPR)
        singles.append((n, t, v))
    best_single = max(singles, key=lambda r: r[1])

    rows_out = [
        ("fixed blend8", t8, v8),
        ("uniform z-avg", tu, vu),
        (f"best single ({best_single[0]})", best_single[1], best_single[2]),
    ]

    # ---- Approach A: span-family tagging -----------------------------------
    # HONEST PROTOCOL: family tags for FITTING (train) use true labels (that's
    # ordinary supervised fitting). Family tags for REPORTING (val) and for
    # TEST must NOT touch labels -> predict pseudo-spans from the blend8
    # baseline thresholded at a TRAIN-only FPR=0.1% operating point, then
    # assign_family on the predicted span using only HSMM channel obs.
    print("\n[A] span-family tags (labeled spans on train; predicted spans on val/test) ...")
    tagsA_tr = np.concatenate(tags_from_labels(tr_rows, tr_obs))

    def docs_split(flat, rows):
        out, i = [], 0
        for r in rows:
            n = len(r["token_ids"])
            out.append(flat[i:i + n])
            i += n
        return out

    thr_tr = fpr_threshold(base_tr, y_tr, TARGET_FPR)  # fit on TRAIN only, no val/test leakage
    tagsA_va = np.concatenate(tags_from_predicted_spans(va_obs, docs_split(base_va, va_rows), thr_tr))
    for fam in FAMILIES:
        n_tr = int((tagsA_tr == FAMILIES.index(fam)).sum())
        n_va = int((tagsA_va == FAMILIES.index(fam)).sum())
        print(f"    {fam:9s} train={n_tr:6d}  val(predicted)={n_va:6d}")

    print("  fitting per-family weights (train, greedy coord-ascent) ...")
    famw_A, tA, vA = greedy_fit(names, S_tr, S_va, y_tr, y_va, tagsA_tr, tagsA_va,
                                 base_tr, base_va, WM_FAMILIES, rounds=2)
    rows_out.append(("dynamic A (span-family, hard route)", tA, vA))

    # test-time: refit the threshold on train+val (standard "refit for test"
    # pattern used elsewhere in this codebase) and predict spans on test.
    y_trva = np.concatenate([y_tr, y_va])
    base_trva = np.concatenate([base_tr, base_va])
    thr_trva = fpr_threshold(base_trva, y_trva, TARGET_FPR)
    tagsA_te = np.concatenate(tags_from_predicted_spans(te_obs, docs_split(base_te, te_rows), thr_trva))
    final_A_te = compose(base_te, S_te, tagsA_te, famw_A)

    # ---- Approach B: per-token soft tags (no labels needed for tagging) ---
    print("\n[B] per-token channel-argmax tags (no span aggregation) ...")
    tagsB_tr = np.concatenate(tags_from_tokens(tr_obs))
    tagsB_va = np.concatenate(tags_from_tokens(va_obs))
    tagsB_te = np.concatenate(tags_from_tokens(te_obs))
    for fam in FAMILIES:
        n_tr = int((tagsB_tr == FAMILIES.index(fam)).sum())
        n_va = int((tagsB_va == FAMILIES.index(fam)).sum())
        print(f"    {fam:9s} train={n_tr:6d}  val={n_va:6d}")

    print("  fitting per-family weights (train, greedy coord-ascent) ...")
    famw_B, tB, vB = greedy_fit(names, S_tr, S_va, y_tr, y_va, tagsB_tr, tagsB_va,
                                 base_tr, base_va, WM_FAMILIES, rounds=2)
    rows_out.append(("dynamic B (per-token argmax, hard route)", tB, vB))
    final_B_te = compose(base_te, S_te, tagsB_te, famw_B)

    print("\n=== summary ===")
    print(f"{'method':42s} {'train':>8s} {'val':>8s}")
    for name, t, v in rows_out:
        print(f"{name:42s} {t:8.4f} {v:8.4f}")
    print(f"\nblend13 val bar: {VAL_BAR_BLEND13:.4f}   fixed blend8 val: {v8:.4f}")

    best_dyn_name, best_dyn_t, best_dyn_v = max(
        [r for r in rows_out if r[0].startswith("dynamic")], key=lambda r: r[2])
    final_te = final_A_te if best_dyn_name.startswith("dynamic A") else final_B_te
    famw_used = famw_A if best_dyn_name.startswith("dynamic A") else famw_B

    beat_13 = best_dyn_v > VAL_BAR_BLEND13
    beat_8_margin = best_dyn_v > v8 + 0.005
    wrote = None
    if beat_13 or beat_8_margin:
        lo, hi = final_te.min(), final_te.max()
        out = os.path.join(HERE, "scores_test_hsmm_dynamic.jsonl")
        with open(out, "w") as fh:
            i = 0
            for r in te_rows:
                n = len(r["token_ids"])
                sc = np.round((final_te[i:i + n] - lo) / (hi - lo + 1e-12), 6)
                i += n
                fh.write(json.dumps({"document_id": r["document_id"],
                                     "scores": [float(x) for x in sc]},
                                    separators=(",", ":")) + "\n")
        wrote = out
        print(f"\nBEST dynamic variant beats a bar -> wrote {out}")
    else:
        print("\nNo dynamic variant beat blend13 val bar or blend8+0.005 -> no test file written.")

    with open(os.path.join(HERE, "DYNAMIC_BLEND_REPORT.md"), "w") as fh:
        fh.write(_report(names, rows_out, famw_A, tA, vA, famw_B, tB, vB,
                          v8, t8, best_dyn_name, best_dyn_t, best_dyn_v, wrote))
    print("wrote DYNAMIC_BLEND_REPORT.md")


def _fmt_w(names, w):
    idx = {n: i for i, n in enumerate(names)}
    return {n: round(float(w[idx[n]]), 2) for n in names if abs(w[idx[n]]) > 1e-9}


def _report(names, rows_out, famw_A, tA, vA, famw_B, tB, vB, v8, t8,
            best_dyn_name, best_dyn_t, best_dyn_v, wrote):
    lines = []
    lines.append("# Dynamic per-family blend routing — local-only experiment\n")
    lines.append("Idea: instead of one fixed z-weight vector for every token, use a")
    lines.append("baseline blend to bucket tokens into watermark families (gumbel,")
    lines.append("textseal, kgw, unigram, unknown, clean), then let each family route")
    lines.append("to its own best member(s) from the healthy pool. Two tagging")
    lines.append("approaches tried: (A) span-family from TRAIN labeled spans via")
    lines.append("`assign_family` (val/test: predicted spans from the blend8 baseline")
    lines.append("thresholded at a TRAIN-only FPR=0.1% operating point -- no label")
    lines.append("leakage), (B) per-token channel-argmax with no span aggregation")
    lines.append("(usable identically on train/val/test, no label dependency at all).\n")
    lines.append("## Results\n")
    lines.append("| method | train TPR | val TPR |")
    lines.append("|---|---|---|")
    for name, t, v in rows_out:
        lines.append(f"| {name} | {t:.4f} | {v:.4f} |")
    lines.append("")
    lines.append(f"blend13 val bar: 0.5153. Fixed blend8 val: {v8:.4f} (train {t8:.4f}).\n")
    lines.append("## Per-family routing chosen (approach A, span-family)\n")
    for fam in WM_FAMILIES:
        if fam in famw_A:
            lines.append(f"- **{fam}**: {_fmt_w(names, famw_A[fam])}")
        else:
            lines.append(f"- **{fam}**: kept baseline blend8 (too few train tokens or no gain)")
    lines.append(f"\napproach A: train {tA:.4f}, val {vA:.4f}\n")
    lines.append("## Per-family routing chosen (approach B, per-token argmax)\n")
    for fam in WM_FAMILIES:
        if fam in famw_B:
            lines.append(f"- **{fam}**: {_fmt_w(names, famw_B[fam])}")
        else:
            lines.append(f"- **{fam}**: kept baseline blend8 (too few train tokens or no gain)")
    lines.append(f"\napproach B: train {tB:.4f}, val {vB:.4f}\n")
    lines.append("## Verdict\n")
    if best_dyn_v > v8 + 0.005 or best_dyn_v > 0.5153:
        lines.append(f"Dynamic routing ({best_dyn_name}) val {best_dyn_v:.4f} beat a bar "
                      f"(blend8 {v8:.4f} / blend13 0.5153).")
    else:
        lines.append(f"Dynamic routing did NOT beat blend8 (+0.005) or blend13's val bar "
                      f"locally. Best dynamic variant: {best_dyn_name} val {best_dyn_v:.4f} "
                      f"vs blend8 {v8:.4f}.")
    if wrote:
        lines.append(f"\nWrote test scores: `{os.path.basename(wrote)}` "
                      f"(NOT submitted to leaderboard — local eval only per instructions).")
    else:
        lines.append("\nNo test file written (bar not cleared).")
    lines.append("\n## Pitfalls observed")
    lines.append("- **Label noise / tiny families**: KGW and unigram labeled spans are "
                  "extremely rare in train (run.py's own comment: 0 assignable unigram "
                  "spans in train), so any per-family weight fit on those buckets is "
                  "fit on a handful of tokens -> high variance, gated out here by the "
                  "`n>=20 token` guard in `greedy_fit`.")
    lines.append("- **180-doc overfit**: greedy coordinate ascent selects on TRAIN TPR "
                  "only; the val column is a genuine holdout check, not part of the "
                  "objective, but with this few labeled docs a family bucket that looks "
                  "good on train can still be luck.")
    lines.append("- **Family misassignment on test (approach A)**: test spans are "
                  "*predicted* from a noisy baseline threshold, not known; a wrong "
                  "predicted span boundary feeds the wrong tokens into "
                  "`assign_family`, and genuinely-watermarked tokens the baseline "
                  "misses never get routed at all (they stay on the baseline blend, "
                  "same as before) -- so approach A's test-time upside is capped by "
                  "the baseline's own recall.")
    lines.append("- **Approach B noise**: single-token channel evidence (no span "
                  "smoothing) is much noisier than span-level z-tests; the u>=0.75 "
                  "cutoff is a heuristic, not fit to the null distribution's actual "
                  "tail, so tagging precision is unverified beyond the TPR check "
                  "itself.")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
