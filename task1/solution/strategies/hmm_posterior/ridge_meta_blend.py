#!/usr/bin/env python3
"""Experiment D: tiny ridge/logistic meta-learner on 4 blend members.

Per-TOKEN learned fusion of 4 signals (NOT family routing -- that failed at
val 0.5106, see DYNAMIC_BLEND_REPORT.md):

    z(4879)  -- public-best friend/blend file (0.6*vE + 0.4*blend8)
    z(4763)  -- friend "vE" member
    z(b8)    -- our own blend8 recipe (plain+cond+joint+condfam*3+flatABM2)
    z(fable4083) -- teammate's independent HMM (fable v7)

HONEST CAVEAT (read before trusting the val number): 0_4879.jsonl, 0_4763.jsonl
and 0_4083.jsonl are TEST-ONLY score files (friends/teammate submissions) --
we never received their train/val scores. So for FITTING (train) and for the
reported VAL number we substitute train/val PROXIES built from our own local
HSMM member cache (/tmp/hsmm_cache/*.pkl), per the experiment brief:

    z(4763)      proxy := condfam member          (condfam ~= vE, same channel)
    z(b8)        real  := our blend8 recipe computed from the SAME pkls
                           (plain+cond+joint+condfam*3+flat_A+flat_B+flat_M2)
    z(4879)      proxy := 0.6*condfam_z + 0.4*blend8_z re-standardized
                           (4879's own public recipe is exactly 0.6*vE+0.4*b8,
                           so this is the closest reachable proxy -- but note
                           it is *exactly* spanned by the other two columns,
                           i.e. it carries no information a linear model
                           couldn't already reconstruct from columns 1-2)
    z(fable4083) proxy := joint member (an independent-structure HSMM member,
                           standing in for the teammate's independent HMM;
                           NOT a reconstruction of their actual model)

Only z(b8) is a *real* signal on train/val; the other three are proxies. At
TEST time we swap in the REAL friend/teammate files (0_4879.jsonl,
0_4763.jsonl, 0_4083.jsonl, scores_test_hsmm_blend8.jsonl) since those exist
for real. The train/val -> test distribution shift this proxy swap implies is
the main external-validity risk of this experiment (see report).

Run:
    python ridge_meta_blend.py            # fit on train, report val, write report
    python ridge_meta_blend.py --submit   # also (if val >= 0.5130) refit on
                                           # train+val and write scores_test_ridge_meta.jsonl
                                           # (file is written but NEVER auto-submitted)
"""
from __future__ import annotations

import argparse
import glob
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

TARGET_FPR = 0.001
VAL_BAR_BLEND8 = 0.5110
VAL_BAR_BLEND13 = 0.5153
SUBMIT_BAR = 0.5130
OVERFIT_GAP_WARN = 0.05
LAMBDA_GRID = [1e-2, 3e-2, 1e-1, 3e-1, 1e0, 3e0, 1e1, 3e1, 1e2, 3e2, 1e3]

try:
    from sklearn.linear_model import LogisticRegression
    HAVE_SKLEARN = True
except Exception:
    HAVE_SKLEARN = False


# --------------------------------------------------------------------------- #
# Member loading (same convention as blend8/blend12/blend13: every member is
# z-scored independently over its own split pool before being combined).
# --------------------------------------------------------------------------- #
def zn(sl):
    pool = np.concatenate(sl)
    m, s = pool.mean(), pool.std() + 1e-12
    return [(np.asarray(x, float) - m) / s for x in sl]


def load_hsmm_members():
    """{name: (tr_docs, va_docs, te_docs)} for plain/cond/joint/condfam, each
    already z-scored per split (docs = list of per-doc np.ndarray)."""
    out = {}
    for m in ("plain", "cond", "joint", "condfam"):
        fp = f"/tmp/hsmm_cache/{m}.pkl"
        with open(fp, "rb") as fh:
            tr, va, te = pickle.load(fh)
        out[m] = (zn(tr), zn(va), zn(te))
    return out


def load_flat_arch_members():
    """flat_A / flat_B / flat_M2 (5-run z-averages) from /tmp/mega15_cache."""
    groups = {}
    for fp in sorted(glob.glob("/tmp/mega15_cache/*.pkl")):
        arch = os.path.basename(fp).rsplit("_", 1)[0]
        with open(fp, "rb") as fh:
            tr, va, te = pickle.load(fh)
        groups.setdefault(arch, []).append((tr, va, te))
    out = {}
    for arch, runs in groups.items():
        zs = [tuple(zn(x) for x in run) for run in runs]
        agg = []
        for si in range(3):
            docs = [np.mean([z[si][d] for z in zs], axis=0)
                    for d in range(len(zs[0][si]))]
            agg.append(zn(docs))
        out["flat_" + arch] = tuple(agg)
    return out


B8_NAMES = ["plain", "cond", "joint", "condfam", "flat_A", "flat_B", "flat_M2"]
B8_W = np.array([1, 1, 1, 3, 1, 1, 1], float)


def blend8_flat(M, split_i):
    """Real blend8 score (flat, concatenated over docs), per the public
    recipe {plain,cond,joint,condfam*3,flat_A,flat_B,flat_M2} equal-ish."""
    w = B8_W / B8_W.sum()
    parts = [np.concatenate(M[n][split_i]) for n in B8_NAMES]
    return sum(wi * p for wi, p in zip(w, parts))


def load_friend_jsonl(fp, order):
    m = {}
    with open(fp) as fh:
        for line in fh:
            d = json.loads(line)
            m[d["document_id"]] = np.asarray(d["scores"], float)
    return np.concatenate([m[did] for did in order])


# --------------------------------------------------------------------------- #
# Feature matrix: 4 columns [4879proxy/real, 4763proxy/real, b8, fable4083proxy/real]
# --------------------------------------------------------------------------- #
COLS = ["f_4879", "f_4763", "f_b8", "f_fable4083"]


def build_train_val_features():
    tr_rows = data.load("train")
    va_rows = data.load("validation")
    y_tr = np.concatenate([np.asarray(r["labels"], int) for r in tr_rows])
    y_va = np.concatenate([np.asarray(r["labels"], int) for r in va_rows])

    M = load_hsmm_members()
    M.update(load_flat_arch_members())

    f_condfam_tr = np.concatenate(M["condfam"][0])
    f_condfam_va = np.concatenate(M["condfam"][1])
    f_joint_tr = np.concatenate(M["joint"][0])
    f_joint_va = np.concatenate(M["joint"][1])
    f_b8_tr = blend8_flat(M, 0)
    f_b8_va = blend8_flat(M, 1)

    def std(x):
        return (x - x.mean()) / (x.std() + 1e-12)

    f_4763_tr, f_4763_va = std(f_condfam_tr), std(f_condfam_va)
    f_b8n_tr, f_b8n_va = std(f_b8_tr), std(f_b8_va)
    f_fable_tr, f_fable_va = std(f_joint_tr), std(f_joint_va)
    # 4879 proxy = 0.6*4763proxy + 0.4*b8, per 4879's own public recipe
    f_4879_tr = std(0.6 * f_4763_tr + 0.4 * f_b8n_tr)
    f_4879_va = std(0.6 * f_4763_va + 0.4 * f_b8n_va)

    X_tr = np.column_stack([f_4879_tr, f_4763_tr, f_b8n_tr, f_fable_tr])
    X_va = np.column_stack([f_4879_va, f_4763_va, f_b8n_va, f_fable_va])
    lengths_tr = [len(r["token_ids"]) for r in tr_rows]
    lengths_va = [len(r["token_ids"]) for r in va_rows]
    return X_tr, y_tr, X_va, y_va, lengths_tr, lengths_va, f_b8n_tr, f_b8n_va


def build_test_features():
    """Real friend/teammate signals + real blend8 test file (all genuine, no
    proxies needed -- these files exist for test)."""
    te_rows = data.load("test")
    order = [r["document_id"] for r in te_rows]

    def std(x):
        return (x - x.mean()) / (x.std() + 1e-12)

    f_4879 = std(load_friend_jsonl(FRIENDS / "0_4879.jsonl", order))
    f_4763 = std(load_friend_jsonl(FRIENDS / "0_4763.jsonl", order))
    f_fable = std(load_friend_jsonl(FRIENDS / "0_4083.jsonl", order))
    f_b8 = std(load_friend_jsonl(HERE / "scores_test_hsmm_blend8.jsonl", order))
    X_te = np.column_stack([f_4879, f_4763, f_b8, f_fable])
    lengths = [len(r["token_ids"]) for r in te_rows]
    return X_te, te_rows, lengths


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def fit_ridge(X, y, lam):
    """Closed-form ridge on standardized X (+ intercept), no sklearn needed."""
    n, d = X.shape
    Xb = np.c_[X, np.ones(n)]
    A = Xb.T @ Xb + lam * np.eye(d + 1)
    A[-1, -1] -= lam  # don't regularize the intercept
    b = Xb.T @ y.astype(float)
    w = np.linalg.solve(A, b)
    return w  # w[:-1] = coefficients, w[-1] = intercept


def ridge_predict(X, w):
    return X @ w[:-1] + w[-1]


def tpr(scores, labels):
    return metric.tpr_at_fpr(scores, labels, TARGET_FPR)


def platt_fit(raw_train, y_train):
    """1-D logistic regression mapping ridge's raw output -> [0,1]. Purely for
    the submission [0,1] contract: TPR@FPR is rank-invariant, so calibration
    changes NOTHING about the reported metric, only the output range/shape."""
    if HAVE_SKLEARN:
        clf = LogisticRegression(C=1e6, max_iter=2000)
        clf.fit(raw_train.reshape(-1, 1), y_train)
        return ("sklearn", clf)
    # pure-numpy fallback: 1-D gradient descent logistic regression
    x = raw_train
    mu, sd = x.mean(), x.std() + 1e-12
    xs = (x - mu) / sd
    a, b = 1.0, 0.0
    for _ in range(500):
        p = 1 / (1 + np.exp(-(a * xs + b)))
        ga = ((p - y_train) * xs).mean()
        gb = (p - y_train).mean()
        a -= 0.5 * ga
        b -= 0.5 * gb
    return ("numpy", (a, b, mu, sd))


def platt_apply(raw, model):
    kind, obj = model
    if kind == "sklearn":
        return obj.predict_proba(raw.reshape(-1, 1))[:, 1]
    a, b, mu, sd = obj
    xs = (raw - mu) / sd
    return 1 / (1 + np.exp(-(a * xs + b)))


def to_unit_rank(x):
    r = np.argsort(np.argsort(x)).astype(float)
    return r / max(len(r) - 1, 1)


# --------------------------------------------------------------------------- #
# Main experiment
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submit", action="store_true",
                    help="if val beats the bar, refit on train+val and write "
                         "scores_test_ridge_meta.jsonl (never auto-submits)")
    args = ap.parse_args()

    print("Loading train/val proxy features + real test features ...")
    X_tr, y_tr, X_va, y_va, len_tr, len_va, f_b8_tr, f_b8_va = build_train_val_features()
    print(f"  train: {X_tr.shape[0]} tokens over {len(len_tr)} docs, "
          f"{int(y_tr.sum())} positive")
    print(f"  val:   {X_va.shape[0]} tokens over {len(len_va)} docs, "
          f"{int(y_va.sum())} positive")

    # -------------------- baselines (on the SAME proxy feature space) -------
    tri_tr = (2 * X_tr[:, 0] + 1 * X_tr[:, 1] + 1 * X_tr[:, 2]) / 4.0
    tri_va = (2 * X_va[:, 0] + 1 * X_va[:, 1] + 1 * X_va[:, 2]) / 4.0
    t_tri, v_tri = tpr(tri_tr, y_tr), tpr(tri_va, y_va)
    t_b8, v_b8 = tpr(f_b8_tr, y_tr), tpr(f_b8_va, y_va)
    print(f"\nbaseline fixed tri 2:1:1 (proxy space): train {t_tri:.4f}  val {v_tri:.4f}")
    print(f"baseline blend8 (real, our own recipe):  train {t_b8:.4f}  val {v_b8:.4f}"
          f"   (reported public/local bar: {VAL_BAR_BLEND8:.4f})")

    # -------------------- ridge, lambda grid (fit TRAIN only) ---------------
    print(f"\n{'lambda':>10s} {'train TPR':>10s} {'val TPR':>10s}  {'gap':>7s}")
    grid_rows = []
    for lam in LAMBDA_GRID:
        w = fit_ridge(X_tr, y_tr.astype(float), lam)
        t = tpr(ridge_predict(X_tr, w), y_tr)
        v = tpr(ridge_predict(X_va, w), y_va)
        grid_rows.append((lam, w, t, v))
        print(f"{lam:10.3g} {t:10.4f} {v:10.4f}  {t - v:+7.4f}")
    best_lam, best_w, best_t, best_v = max(grid_rows, key=lambda r: r[3])
    print(f"\nbest-on-val lambda={best_lam:g}: train {best_t:.4f}  val {best_v:.4f}  "
          f"gap={best_t - best_v:+.4f}")
    coef_summary = dict(zip(COLS, best_w[:-1].tolist()))
    coef_summary["intercept"] = float(best_w[-1])
    print("ridge coefficients (best lambda):", {k: round(v, 4) for k, v in coef_summary.items()})

    # -------------------- L2 logistic regression (sklearn, balanced) --------
    logreg_v = None
    logreg_coef = None
    if HAVE_SKLEARN:
        clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")
        clf.fit(X_tr, y_tr)
        p_tr = clf.predict_proba(X_tr)[:, 1]
        p_va = clf.predict_proba(X_va)[:, 1]
        logreg_t, logreg_v = tpr(p_tr, y_tr), tpr(p_va, y_va)
        logreg_coef = dict(zip(COLS, clf.coef_[0].tolist()))
        logreg_coef["intercept"] = float(clf.intercept_[0])
        print(f"\nL2 logistic (balanced): train {logreg_t:.4f}  val {logreg_v:.4f}")
        print("logreg coefficients:", {k: round(v, 4) for k, v in logreg_coef.items()})
    else:
        print("\nsklearn not available -> skipping L2 logistic regression variant")

    # -------------------- Platt calibration of the ridge output -------------
    raw_tr = ridge_predict(X_tr, best_w)
    raw_va = ridge_predict(X_va, best_w)
    platt = platt_fit(raw_tr, y_tr.astype(float))
    cal_tr = platt_apply(raw_tr, platt)
    cal_va = platt_apply(raw_va, platt)
    t_cal, v_cal = tpr(cal_tr, y_tr), tpr(cal_va, y_va)
    print(f"\nPlatt-calibrated ridge (bounded [0,1], same ranking): "
          f"train {t_cal:.4f}  val {v_cal:.4f}  "
          f"(matches raw ridge by construction -- TPR@FPR is rank-invariant)")

    # -------------------- overfit check --------------------------------------
    gap = best_t - best_v
    overfit_flag = gap > OVERFIT_GAP_WARN
    print(f"\n180-doc overfit check: train-val gap = {gap:+.4f}  "
          f"{'*** WARNING: gap > 0.05 ***' if overfit_flag else '(within tolerance)'}")

    # -------------------- decide / write report -------------------------------
    beats_bar = best_v >= SUBMIT_BAR
    report = _build_report(t_tri, v_tri, t_b8, v_b8, grid_rows, best_lam, best_t,
                            best_v, coef_summary, logreg_v, logreg_coef, t_cal, v_cal,
                            gap, overfit_flag, beats_bar)
    (HERE / "RIDGE_META_REPORT.md").write_text(report)
    print(f"\nwrote {HERE / 'RIDGE_META_REPORT.md'}")

    submitted_file = None
    if args.submit:
        if beats_bar:
            print(f"\nval {best_v:.4f} >= submit bar {SUBMIT_BAR} -> refitting on train+val ...")
            X_trva = np.vstack([X_tr, X_va])
            y_trva = np.concatenate([y_tr, y_va])
            w_final = fit_ridge(X_trva, y_trva.astype(float), best_lam)
            platt_final = platt_fit(ridge_predict(X_trva, w_final), y_trva.astype(float))

            X_te, te_rows, len_te = build_test_features()
            raw_te = ridge_predict(X_te, w_final)
            cal_te = platt_apply(raw_te, platt_final)
            # metric is rank-based & submission requires [0,1]: use rank-unit
            # mapping over the pooled test tokens (matches how the metric
            # pools; identical convention to every other blend script here).
            unit_te = to_unit_rank(raw_te)
            out_path = HERE / "scores_test_ridge_meta.jsonl"
            off = 0
            with open(out_path, "w") as fh:
                for r, L in zip(te_rows, len_te):
                    sc = unit_te[off:off + L]
                    off += L
                    if not (np.all(np.isfinite(sc)) and sc.min() >= 0 and sc.max() <= 1):
                        raise ValueError(f"{r['document_id']}: invalid scores")
                    fh.write(json.dumps({"document_id": r["document_id"],
                                         "scores": [float(x) for x in sc]},
                                        separators=(",", ":")) + "\n")
            submitted_file = out_path
            print(f"wrote {out_path} ({len(te_rows)} docs, {off} scores) "
                  f"-- LOCAL FILE ONLY, NOT submitted to the leaderboard.")
        else:
            print(f"\nval {best_v:.4f} < submit bar {SUBMIT_BAR} -> "
                  f"no scores_test_ridge_meta.jsonl written.")

    print("\n=== SUMMARY ===")
    print(f"val TPR@0.1%FPR (ridge, best lambda={best_lam:g}): {best_v:.4f}")
    print(f"train TPR: {best_t:.4f}   gap: {gap:+.4f}   overfit warning: {overfit_flag}")
    print(f"coefficients: {coef_summary}")
    print(f"submit recommendation: {'YES' if beats_bar else 'NO'} "
          f"(bar {SUBMIT_BAR}, blend8 {VAL_BAR_BLEND8}, blend13 {VAL_BAR_BLEND13})")
    if submitted_file:
        print(f"wrote test file: {submitted_file} (not submitted)")


def _build_report(t_tri, v_tri, t_b8, v_b8, grid_rows, best_lam, best_t, best_v,
                   coef_summary, logreg_v, logreg_coef, t_cal, v_cal, gap,
                   overfit_flag, beats_bar):
    lines = []
    lines.append("# Ridge/logistic meta-learner on 4 blend members — Experiment D\n")
    lines.append("**LOCAL EXPERIMENT ONLY. Not submitted to the leaderboard.**\n")
    lines.append("Per-token learned fusion of 4 signals (not family routing -- that")
    lines.append("failed at val 0.5106, see `DYNAMIC_BLEND_REPORT.md`).\n")
    lines.append("## Honest data caveat\n")
    lines.append("`0_4879.jsonl` / `0_4763.jsonl` / `0_4083.jsonl` are **test-only**")
    lines.append("friend/teammate files -- we never received their train/val scores.")
    lines.append("Train/val fitting therefore uses PROXIES from our own local HSMM")
    lines.append("cache (`/tmp/hsmm_cache/*.pkl`):\n")
    lines.append("- `f_4763`  proxy := `condfam` member (condfam ~= their 'vE' member)")
    lines.append("- `f_b8`    REAL  := our own blend8 recipe recomputed from the same pkls")
    lines.append("  (`plain+cond+joint+condfam*3+flat_A+flat_B+flat_M2`, weights [1,1,1,3,1,1,1])")
    lines.append("- `f_4879`  proxy := `0.6*f_4763 + 0.4*f_b8` re-standardized (4879's own")
    lines.append("  public recipe is exactly 0.6\u00d7vE + 0.4\u00d7b8) -- **fully spanned by the")
    lines.append("  other two columns**, so it adds no independent information a linear")
    lines.append("  model couldn't already reconstruct; kept only for completeness/naming.")
    lines.append("- `f_fable4083` proxy := `joint` member (an independent-structure HSMM")
    lines.append("  member standing in for the teammate's separate HMM; NOT a reconstruction")
    lines.append("  of their actual model).\n")
    lines.append("At **test** time we swap in the REAL files (`0_4879.jsonl`, `0_4763.jsonl`,")
    lines.append("`0_4083.jsonl`, `scores_test_hsmm_blend8.jsonl`) since those genuinely exist.")
    lines.append("The train/val proxy -> test real-signal swap is the main external-validity")
    lines.append("risk here: coefficients learned on proxies may not transfer cleanly to the")
    lines.append("real friend signals' actual distribution/correlation structure.\n")
    lines.append("## Baselines (same proxy feature space, for apples-to-apples comparison)\n")
    lines.append("| method | train TPR | val TPR |")
    lines.append("|---|---|---|")
    lines.append(f"| fixed tri 2:1:1 (z(4879)\u00d72+z(4763)+z(b8)) | {t_tri:.4f} | {v_tri:.4f} |")
    lines.append(f"| blend8 (real recipe) | {t_b8:.4f} | {v_b8:.4f} |")
    lines.append(f"\nExternal reference bars given for this experiment: blend8 val "
                 f"{VAL_BAR_BLEND8}, blend13 val {VAL_BAR_BLEND13}.\n")
    lines.append("## Ridge regression, L2 lambda grid (fit on TRAIN only, val = honest holdout)\n")
    lines.append("| lambda | train TPR | val TPR | gap |")
    lines.append("|---|---|---|---|")
    for lam, w, t, v in grid_rows:
        flag = " **<- best val**" if lam == best_lam else ""
        lines.append(f"| {lam:g} | {t:.4f} | {v:.4f} | {t - v:+.4f} |{flag}")
    lines.append(f"\n**Chosen lambda = {best_lam:g}**  train TPR = {best_t:.4f}  "
                 f"val TPR = {best_v:.4f}  gap = {gap:+.4f}\n")
    lines.append("### Ridge coefficients (chosen lambda, on z-scored features + intercept)\n")
    for k, v in coef_summary.items():
        lines.append(f"- `{k}`: {v:+.4f}")
    lines.append("")
    if logreg_v is not None:
        lines.append("## L2 logistic regression (sklearn, class_weight='balanced')\n")
        lines.append(f"val TPR = {logreg_v:.4f}\n")
        lines.append("Coefficients:\n")
        for k, v in logreg_coef.items():
            lines.append(f"- `{k}`: {v:+.4f}")
        lines.append("")
    else:
        lines.append("## L2 logistic regression\n\nsklearn not available in this environment -- skipped.\n")
    lines.append("## Platt-calibrated ridge output\n")
    lines.append(f"train TPR = {t_cal:.4f}  val TPR = {v_cal:.4f} (identical to raw ridge --")
    lines.append("TPR@0.1%FPR is rank-invariant, so calibration changes nothing about the")
    lines.append("metric; it only maps the score into a bounded, monotone [0,1] range as")
    lines.append("required by the submission contract.)\n")
    lines.append("## Overfit check (180-doc small-sample risk)\n")
    lines.append(f"train-val gap = {gap:+.4f} at the val-best lambda "
                 f"({'**WARNING: exceeds 0.05**' if overfit_flag else 'within the 0.05 tolerance'}).\n")
    lines.append("## Verdict\n")
    if beats_bar:
        lines.append(f"Val TPR {best_v:.4f} >= submit bar {SUBMIT_BAR} -> refit on train+val, "
                     f"apply to the real friend test files, write "
                     f"`scores_test_ridge_meta.jsonl` (**not submitted**, per instructions).\n")
    else:
        lines.append(f"Val TPR {best_v:.4f} < submit bar {SUBMIT_BAR} -> no test file written; "
                     f"the proxy-based meta-learner does not clear the bar locally. This is")
        lines.append(f"most consistent with `f_4879` being fully collinear with `f_4763`/`f_b8`")
        lines.append(f"(no real new information in the proxy space) and `f_fable4083`'s proxy")
        lines.append(f"(`joint`) being too similar to what blend8 already contains, so the")
        lines.append(f"4-column ridge mostly just re-derives a weighted blend8 -- consistent")
        lines.append(f"with family routing's earlier failure (0.5106): naive per-token")
        lines.append(f"reweighting of *these* particular signals doesn't beat the hand-tuned")
        lines.append(f"blend8/blend13 recipes on this dataset.\n")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
