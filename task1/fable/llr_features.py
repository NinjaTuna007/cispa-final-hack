"""Exact Neyman-Pearson per-token LLRs for Gumbel-max / TextSeal.

Gumbel-max sampling: candidate i gets u_i = PRF(context, i, key) ~ U(0,1) iid;
emitted token x = argmax u_i^{1/p_i}. Marginally P(x)=p_x, and conditionally on
x being emitted, u_x = z^{p_x} with z ~ U(0,1). Hence for the observed u at a
watermarked position:
    f_wm(u | p) = (1/p) u^{1/p - 1},   f_null(u) = 1
    LLR_gumbel = -log p + (1/p - 1) log u.
TextSeal (dual key, routing 50/50): one key carries the watermark, the other is
null, so LR = 0.5*LR(u_a) + 0.5*LR(u_b);  LLR_ts = log of that.

p = exp(logp) from the teacher-forced TRUE generator (Qwen2.5-7B) cache.
Non-novel (repeated ngram context+token) positions give duplicated PRF values:
LLR forced to 0 there. u clamped away from {0,1} (PRF is quantized to 8191).

Provides per-doc arrays and windowed mean features.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SOL = HERE.parent / "solution"
sys.path.insert(0, str(SOL))
sys.path.insert(0, str(SOL / "strategies" / "textseal_gumbel"))
from common import data                      # noqa: E402
import wm_detect as prf                      # noqa: E402

FEAT7B = SOL / "common" / "feat_cache" / "Qwen2.5-7B-Instruct"

U_EPS = 1.0 / (2 * 8191)
P_MIN = 1e-3
LLR_CLIP = 12.0


def _u_per_key(t, ngram, key):
    n = len(t)
    w, tg = prf._windows_targets(t, ngram)
    u = np.full(n, 0.5)
    if w.shape[0]:
        r = prf._prf_uniform(w, tg, key)
        u[ngram:] = r
    return np.clip(u, U_EPS, 1 - U_EPS)


def _lr_gumbel(u, p):
    """pointwise LR (not log) f_wm/f_null for gumbel channel."""
    p = np.clip(p, P_MIN, 1.0)
    loglr = -np.log(p) + (1.0 / p - 1.0) * np.log(u)
    return np.clip(loglr, -LLR_CLIP, LLR_CLIP)


def doc_llrs(token_ids, logp):
    """Returns dict of per-token LLR arrays for one doc.
    logp: per-token log P(token|prefix) from the 7B cache (col 1)."""
    t = np.asarray(token_ids, np.int64)
    n = len(t)
    p = np.exp(np.clip(logp.astype(np.float64), -20, 0))

    # gumbel (ngram=2, single key)
    ug = _u_per_key(t, prf.GUMBEL_NGRAM, prf.GUMBEL_KEY)
    llr_g = _lr_gumbel(ug, p)
    mg = prf.novelty_mask(t, prf.GUMBEL_NGRAM, "v2")
    llr_g = np.where(mg, llr_g, 0.0)

    # textseal (ngram=3, two keys, mixture)
    ua = _u_per_key(t, prf.TS_NGRAM, prf.TS_KEY_A)
    ub = _u_per_key(t, prf.TS_NGRAM, prf.TS_KEY_B)
    la = _lr_gumbel(ua, p)
    lb = _lr_gumbel(ub, p)
    # log(0.5 e^la + 0.5 e^lb) computed stably
    mx = np.maximum(la, lb)
    llr_t = mx + np.log(0.5 * np.exp(la - mx) + 0.5 * np.exp(lb - mx))
    llr_t = np.clip(llr_t, -LLR_CLIP, LLR_CLIP)
    mt = prf.novelty_mask(t, prf.TS_NGRAM, "v2")
    llr_t = np.where(mt, llr_t, 0.0)

    return {"llr_g": llr_g, "llr_t": llr_t,
            "llr_max": np.maximum(llr_g, llr_t)}


def win_mean(x, half):
    n = len(x)
    cs = np.concatenate([[0.0], np.cumsum(x)])
    idx = np.arange(n)
    a = np.maximum(0, idx - half); b = np.minimum(n, idx + half + 1)
    return (cs[b] - cs[a]) / (b - a)


def win_sum_norm(x, half):
    """windowed sum / sqrt(window len) — scale-stable test statistic."""
    n = len(x)
    cs = np.concatenate([[0.0], np.cumsum(x)])
    idx = np.arange(n)
    a = np.maximum(0, idx - half); b = np.minimum(n, idx + half + 1)
    return (cs[b] - cs[a]) / np.sqrt(b - a)


HALves = (8, 16, 24, 32, 48, 80)


def build_split(split):
    """Returns X_llr (N, F), feat names, groups-compatible order."""
    rows = data.load(split)
    ent = np.load(FEAT7B / f"{split}.npz")
    cols = None
    out = []
    for r in rows:
        t = r["token_ids"]
        lp = ent[r["document_id"]][:, 1]
        d = doc_llrs(t, lp)
        feats = {}
        for ch in ("llr_g", "llr_t", "llr_max"):
            feats[ch] = d[ch]
            for h in HALves:
                feats[f"{ch}_s{h}"] = win_sum_norm(d[ch], h)
        if cols is None:
            cols = list(feats.keys())
        out.append(np.stack([feats[c] for c in cols], 1).astype(np.float32))
    return np.concatenate(out, 0), cols


if __name__ == "__main__":
    from lab import tpr_at_fpr, load_trainval
    X, y, g, names, *_ = load_trainval()
    Xg, cols = build_split("train")
    Xv, _ = build_split("validation")
    Xl = np.concatenate([Xg, Xv], 0)
    assert len(Xl) == len(y)
    print("single-LLR-feature pooled TPR@0.1% (baseline zmax_w22 = "
          f"{tpr_at_fpr(X[:, names.index('zmax_w22')], y):.4f}):")
    for i, c in enumerate(cols):
        v = tpr_at_fpr(Xl[:, i], y)
        if v > 0.15 or c in ("llr_g", "llr_t", "llr_max"):
            print(f"  {c:14s}: {v:.4f}")
    np.save(HERE / "llr_trainval.npy", Xl)
    import json
    (HERE / "llr_cols.json").write_text(json.dumps(cols))
    print("saved llr_trainval.npy")
