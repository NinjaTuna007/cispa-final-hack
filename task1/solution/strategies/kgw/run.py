"""KGW (Kirchenbauer green-list) per-token watermark localizer — end-to-end runner.

Regenerates: scores_validation.jsonl, scores_test.jsonl, and prints the validation
TPR@0.1%FPR via the shared harness.

Method (see REPORT.md for the full write-up):
  1. Per-token GREEN indicator via the official lm-watermarking detector, with the
     greenlist permutation computed on CUDA (the dataset's greenlists were built with
     torch.randperm on a CUDA generator; CPU gives a different permutation -> ~1/3 of
     KGW tokens lose signal). Bit-exact vs the repo (see kgw_detector.selfcheck).
  2. Respect ignore_repeated_ngrams=True: within each doc, a repeated 4-gram context is
     counted only at its first occurrence (this removes repetitive-text green clusters
     that otherwise dominate the false positives at 0.1% FPR — it ~doubles the metric).
  3. Per-token signal = mean over several window scales of a centered green-fraction
     z-score, z_w = (green - gamma*n)/sqrt(n*gamma*(1-gamma)); plus a small boost for
     tokens that are themselves green. Smoothing + multi-scale is robust to the noisy
     0.1%-FPR operating point and to varying KGW span lengths.
  4. Calibrate the score to [0,1] with a logistic fit on TRAIN (monotonic, so it does
     not change the metric; it just yields well-behaved probabilities for the fusion
     stage). `raw` (detector z) is emitted alongside for the fusion agent.

Run:  python run.py            # validation + test
      python run.py --val      # validation only (fast)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOLUTION = HERE.parents[1]  # task1/solution
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SOLUTION))

from common import data, harness, metric  # noqa: E402
from kgw_detector import GreenListEngine, GAMMA, CONTEXT_WIDTH, VOCAB_SIZE  # noqa: E402

# ----------------------------- detector config -----------------------------
HALVES = [12, 18, 25, 35, 50]   # centered window half-widths (window = 2*half+1)
OWN_BIT_BOOST = 0.4             # additive boost to z for tokens that are themselves green
FIRST_SCORED = CONTEXT_WIDTH - 1  # first 3 tokens have no full 4-gram -> unscored

CACHE = HERE / "_cache"
_ENGINE: GreenListEngine | None = None


def engine() -> GreenListEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = GreenListEngine(vocab_size=VOCAB_SIZE, gamma=GAMMA)
    return _ENGINE


# ----------------------------- green bits (cached) --------------------------
def green_bits_for_split(split: str):
    """Per-doc int8 green-indicator arrays g[i] in {0,1} (0 for the 3 unscored heads)."""
    CACHE.mkdir(exist_ok=True)
    rows = data.load(split)
    fp = CACHE / f"green_{split}.npz"
    if fp.exists():
        gs = list(np.load(fp, allow_pickle=True)["gs"])
        return rows, gs
    eng = engine()
    t = time.time()
    gs = []
    for i, r in enumerate(rows):
        g, _ = eng.green_bits(r["token_ids"])
        gs.append(g.astype(np.int8))
        if (i + 1) % 200 == 0:
            print(f"    {split}: {i+1}/{len(rows)} docs, cache={len(eng._cache)}, "
                  f"{time.time()-t:.0f}s")
    np.savez_compressed(fp, gs=np.array(gs, dtype=object))
    print(f"  green bits [{split}]: {len(rows)} docs, "
          f"{sum(len(g) for g in gs)} tokens, {time.time()-t:.1f}s, cache={len(eng._cache)}")
    return rows, gs


# ----------------------------- scoring --------------------------------------
def dedup_keep(token_ids) -> np.ndarray:
    """keep[i]=True iff the 4-gram ending at token i is its first occurrence in the doc.

    Implements ignore_repeated_ngrams=True for the localized (windowed) statistic."""
    n = len(token_ids)
    keep = np.zeros(n, dtype=bool)
    seen: set = set()
    for i in range(FIRST_SCORED, n):
        ng = (token_ids[i - 3], token_ids[i - 2], token_ids[i - 1], token_ids[i])
        if ng not in seen:
            seen.add(ng)
            keep[i] = True
    return keep


def _boxcar_z(g: np.ndarray, keep: np.ndarray, half: int, gamma: float = GAMMA) -> np.ndarray:
    """Centered sliding-window green-fraction z-score, counting only dedup-kept positions."""
    n = len(g)
    m = keep.astype(np.float64)
    gs = g.astype(np.float64) * m
    cs_g = np.concatenate([[0.0], np.cumsum(gs)])
    cs_m = np.concatenate([[0.0], np.cumsum(m)])
    idx = np.arange(n)
    a = np.clip(idx - half, 0, n)
    b = np.clip(idx + half + 1, 0, n)
    green = cs_g[b] - cs_g[a]
    cnt = cs_m[b] - cs_m[a]
    z = (green - gamma * cnt) / np.sqrt(np.maximum(cnt, 1e-9) * gamma * (1 - gamma))
    z[cnt < 1] = 0.0
    return z


def detector_score(g: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Multi-scale mean green-z + own-green-bit boost. This is the raw detector statistic."""
    z = np.mean([_boxcar_z(g, keep, h) for h in HALVES], axis=0)
    return z + OWN_BIT_BOOST * g.astype(np.float64)


# ----------------------------- calibration ----------------------------------
def fit_logistic(scores: np.ndarray, labels: np.ndarray, iters: int = 50):
    """1-D logistic regression (Newton) mapping detector score -> P(label=1).

    Monotonic in `scores`, so it does not affect TPR@FPR; it only yields calibrated
    probabilities in (0,1). Returns (a, b, mu, sd) for p = sigmoid(a*(s-mu)/sd + b)."""
    s = np.asarray(scores, np.float64)
    y = np.asarray(labels, np.float64)
    mu, sd = float(s.mean()), float(s.std() + 1e-9)
    x = (s - mu) / sd
    a, b = 1.0, 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(a * x + b)))
        w = np.clip(p * (1 - p), 1e-6, None)
        g_a = np.sum((p - y) * x)
        g_b = np.sum(p - y)
        h_aa = np.sum(w * x * x) + 1e-6
        h_bb = np.sum(w) + 1e-6
        h_ab = np.sum(w * x)
        det = h_aa * h_bb - h_ab * h_ab
        if abs(det) < 1e-12:
            break
        da = (h_bb * g_a - h_ab * g_b) / det
        db = (h_aa * g_b - h_ab * g_a) / det
        a -= da
        b -= db
        if abs(da) + abs(db) < 1e-9:
            break
    return float(a), float(b), mu, sd


def apply_logistic(scores: np.ndarray, params) -> np.ndarray:
    a, b, mu, sd = params
    x = (np.asarray(scores, np.float64) - mu) / sd
    p = 1.0 / (1.0 + np.exp(-(a * x + b)))
    return np.clip(p, 1e-6, 1.0 - 1e-6)


# ----------------------------- orchestration --------------------------------
def build_calibration():
    rows, gs = green_bits_for_split("train")
    S, Y = [], []
    for r, g in zip(rows, gs):
        keep = dedup_keep(r["token_ids"])
        S.append(detector_score(g, keep))
        Y.append(np.asarray(r["labels"]))
    params = fit_logistic(np.concatenate(S), np.concatenate(Y))
    return params


def make_score_doc(gmap, params):
    """score_doc(row) -> calibrated [0,1] list, using precomputed green bits in gmap."""
    def score_doc(row):
        g = gmap[row["document_id"]]
        keep = dedup_keep(row["token_ids"])
        return apply_logistic(detector_score(g, keep), params).tolist()
    return score_doc


def write_scores(split: str, params, out_name: str, gs=None, rows=None):
    if gs is None or rows is None:
        rows, gs = green_bits_for_split(split)
    out = HERE / out_name
    tmp = out.with_suffix(out.suffix + ".tmp")
    n_tok = 0
    with open(tmp, "w", encoding="utf-8") as fh:
        for r, g in zip(rows, gs):
            keep = dedup_keep(r["token_ids"])
            raw = detector_score(g, keep)
            scores = apply_logistic(raw, params)
            n = len(r["token_ids"])
            assert len(scores) == n == len(raw), (r["document_id"], len(scores), n)
            assert np.all(np.isfinite(scores)) and scores.min() >= 0 and scores.max() <= 1
            fh.write(json.dumps({
                "document_id": r["document_id"],
                "scores": [round(float(v), 6) for v in scores],
                "raw": [round(float(v), 5) for v in raw],
            }, separators=(",", ":")))
            fh.write("\n")
            n_tok += n
    tmp.replace(out)
    print(f"  wrote {out.name}: {len(rows)} docs, {n_tok} tokens")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", action="store_true", help="validation only (skip test)")
    ap.add_argument("--selfcheck", action="store_true", help="verify green bits vs repo, then exit")
    args = ap.parse_args()

    if args.selfcheck:
        from kgw_detector import selfcheck
        selfcheck(6)
        return

    print("=== KGW watermark localizer ===")
    print(f"config: HALVES={HALVES}  OWN_BIT_BOOST={OWN_BIT_BOOST}  "
          f"vocab={VOCAB_SIZE} gamma={GAMMA} dedup=True (CUDA greenlists)")

    params = build_calibration()
    print(f"calibration (logistic a,b,mu,sd) = "
          f"({params[0]:.3f}, {params[1]:.3f}, {params[2]:.3f}, {params[3]:.3f})")

    va_rows, va_gs = green_bits_for_split("validation")
    va_gmap = {r["document_id"]: g for r, g in zip(va_rows, va_gs)}
    score_doc = make_score_doc(va_gmap, params)
    print("\n-- validation (official harness) --")
    tpr = harness.evaluate(score_doc, "validation")
    print(f"  headline: validation TPR@0.1%FPR = {tpr:.4f}")

    print("\n-- writing outputs --")
    write_scores("validation", params, "scores_validation.jsonl", gs=va_gs, rows=va_rows)
    if not args.val:
        write_scores("test", params, "scores_test.jsonl")
    print("done.")


if __name__ == "__main__":
    main()
