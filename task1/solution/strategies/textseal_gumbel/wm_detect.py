"""Per-token watermark detection for the TextSeal + Gumbel-Max families.

Reimplements the *exact* PRF from facebookresearch/textseal
(`textseal/watermarking/core.py`, commit 788fe8b) in vectorized numpy so we can
score ~2M tokens without torch/model/tokenizer. The hash is int64 (torch long)
two's-complement arithmetic; `_verify.py` checks this matches the repo bit-for-bit.

Detection (no model needed): for token at position i with the previous `ngram`
tokens as context w, r = PRF(w, token_i, key) in [0,1); per-token score
    s_i = -ln(1 - r)
is Exp(1) under the null and elevated where the watermark was active.

  * Gumbel-Max : single key, ngram=2, s_i = -ln(1-r).
  * TextSeal   : dual key, ngram=3, early fusion
                 s_i = alpha*(-ln(1-r_a)) + (1-alpha)*(-ln(1-r_b)), alpha=0.5.
"""
from __future__ import annotations

import numpy as np

# --- exact constants from textseal/watermarking/core.py -------------------- #
_PRIMES = np.array(
    [10000019, 10000247, 10000439, 10000643, 10000747,
     10000867, 10000993, 10001213, 10001357, 10001501],
    dtype=np.int64,
)
_P2 = np.int64(100000007)
_P3 = np.int64(500001713)
_P4 = np.int64(15485863)
_M = np.int64(2 ** 13 - 1)        # 8191
_MIXING_PRIME = np.int64(40499)
_MIXING_SHIFT = np.int64(13)

# --- verified watermark params (watermark_config.yaml) --------------------- #
GUMBEL_KEY = 2004683203
GUMBEL_NGRAM = 2
TS_KEY_A = 947821031
TS_KEY_B = 1562881159
TS_NGRAM = 3
TS_ALPHA = 0.5


def _prf_uniform(windows: np.ndarray, targets: np.ndarray, sk: int) -> np.ndarray:
    """Vectorized replica of core.prf_uniform / _hash (int64 wraparound).

    windows: (N, k) int64 context windows in natural order (oldest..newest).
    targets: (N,) int64 observed tokens.  sk: secret key (int).
    Returns (N,) float64 in [0, 1).
    """
    k = windows.shape[1]
    # _weighted_sum: sum_i w[:,i] * primes[i]  (int64, matches torch long)
    w_weighted = (windows * _PRIMES[:k]).sum(axis=1)
    sk64 = np.int64(sk)
    h = (w_weighted + _P2 * targets + _P3 * sk64) * _P4
    h = h * _MIXING_PRIME
    h = h ^ (h >> _MIXING_SHIFT)          # arithmetic shift on signed int64
    h = h % _M                            # numpy % follows divisor sign -> [0, M)
    return h.astype(np.float64) / float(_M)


def _windows_targets(token_ids: np.ndarray, ngram: int):
    """Build (N,ngram) context windows and (N,) targets for positions [ngram,n).

    windows[j] = token_ids[j : j+ngram]  (context for target position j+ngram)
    targets[j] = token_ids[j+ngram]
    """
    n = token_ids.shape[0]
    if n <= ngram:
        return (np.empty((0, ngram), dtype=np.int64),
                np.empty((0,), dtype=np.int64))
    cols = [token_ids[c:c + (n - ngram)] for c in range(ngram)]
    windows = np.stack(cols, axis=1)      # (n-ngram, ngram)
    targets = token_ids[ngram:]           # (n-ngram,)
    return windows, targets


def raw_gumbel(token_ids) -> np.ndarray:
    """Per-token Gumbel-Max score s_i = -ln(1-r), aligned to token positions.

    Length == len(token_ids). Positions [0,ngram) (no full context) are
    backfilled with the first computable score.
    """
    t = np.asarray(token_ids, dtype=np.int64)
    n = t.shape[0]
    out = np.zeros(n, dtype=np.float64)
    w, tg = _windows_targets(t, GUMBEL_NGRAM)
    if w.shape[0] == 0:
        return out
    r = _prf_uniform(w, tg, GUMBEL_KEY)
    s = -np.log1p(-r)                      # -ln(1-r), r<1 always (max (M-1)/M)
    out[GUMBEL_NGRAM:] = s
    out[:GUMBEL_NGRAM] = s[0]
    return out


def raw_textseal(token_ids) -> np.ndarray:
    """Per-token TextSeal early-fusion score, aligned to token positions."""
    t = np.asarray(token_ids, dtype=np.int64)
    n = t.shape[0]
    out = np.zeros(n, dtype=np.float64)
    w, tg = _windows_targets(t, TS_NGRAM)
    if w.shape[0] == 0:
        return out
    r_a = _prf_uniform(w, tg, TS_KEY_A)
    r_b = _prf_uniform(w, tg, TS_KEY_B)
    s = TS_ALPHA * (-np.log1p(-r_a)) + (1.0 - TS_ALPHA) * (-np.log1p(-r_b))
    out[TS_NGRAM:] = s
    out[:TS_NGRAM] = s[0]
    return out


def novelty_mask(token_ids, ngram: int, mode: str = "v2") -> np.ndarray:
    """First-occurrence mask over the doc: True where this position's ngram
    context (v1) or context+token (v2) has not appeared earlier. Repeated
    n-grams yield identical PRF scores that otherwise pile up into spurious
    high windowed means in repetitive (code/formatting) regions -- exactly what
    scoring_method v1/v2 dedup removes. Vectorized (np.unique first-occurrence)."""
    t = np.asarray(token_ids, dtype=np.int64)
    n = t.shape[0]
    mask = np.zeros(n, dtype=bool)
    if n <= ngram:
        return mask
    m = n - ngram
    width = ngram if mode == "v1" else ngram + 1
    grams = np.stack([t[c:c + m] for c in range(width)], axis=1)   # (m, width)
    # indices (in gram space) of the first occurrence of each unique gram
    _, first_idx = np.unique(grams, axis=0, return_index=True)
    novel = np.zeros(m, dtype=bool)
    novel[first_idx] = True
    mask[ngram:] = novel
    return mask


def novelty_mask_slow(token_ids, ngram: int, mode: str = "v2") -> np.ndarray:
    """Reference (Python-loop) novelty mask; kept to validate the vectorized one."""
    t = np.asarray(token_ids, dtype=np.int64)
    n = t.shape[0]
    mask = np.zeros(n, dtype=bool)
    seen = set()
    for pos in range(ngram, n):
        key = (t[pos - ngram:pos].tobytes() if mode == "v1"
               else t[pos - ngram:pos + 1].tobytes())
        if key not in seen:
            seen.add(key)
            mask[pos] = True
    return mask


# --- final detector hyperparameters (tuned on train+val pooled) ------------ #
# H: half-width of the centered/half windows (in tokens). T0: erosion gate
# margin. GATE_W: gate softness (irrelevant at the operating point). Same H for
# both channels worked best; textseal uses THETA_R=0.5 (dual-key early fusion).
H = 26
T0 = 0.5
GATE_W = 4.0
THETA_GUMBEL = 1.0
THETA_TEXTSEAL = TS_ALPHA ** 2 + (1.0 - TS_ALPHA) ** 2   # 0.5


def _gated_center_z(s: np.ndarray, mask: np.ndarray, var: float,
                    h: int = H, t0: float = T0, gate_w: float = GATE_W) -> np.ndarray:
    """Edge-aware per-token z. A centered window of half-width h estimates the
    local mean-shift z (mean 1 under H0), giving strong interior + edge signal.
    A gate = clip((min(z_left, z_right) - t0)/gate_w, 0, 1) built from the two
    non-overlapping half-windows suppresses the boundary 'halo' (negatives just
    outside a span whose centered window bleeds into it): outside a span the
    away-side half-window is null so min<=0 -> gate 0, while span interiors keep
    gate 1. Scores over dedup'd (novel) tokens only."""
    n = s.shape[0]
    x = np.where(mask, s, 0.0)
    mm = mask.astype(np.float64)
    csx = np.concatenate([[0.0], np.cumsum(x)])
    csm = np.concatenate([[0.0], np.cumsum(mm)])
    idx = np.arange(n)
    # centered full window [i-h, i+h]
    lo = np.maximum(0, idx - h)
    hi = np.minimum(n, idx + h + 1)
    cc = csm[hi] - csm[lo]
    cmean = np.where(cc > 0, (csx[hi] - csx[lo]) / np.maximum(cc, 1.0), 1.0)
    zc = (cmean - 1.0) * np.sqrt(np.maximum(cc, 0.0) / var)
    # left half [i-h+1, i] and right half [i, i+h-1]
    l0 = np.maximum(0, idx - h + 1)
    lc = csm[idx + 1] - csm[l0]
    lmean = np.where(lc > 0, (csx[idx + 1] - csx[l0]) / np.maximum(lc, 1.0), 1.0)
    r1 = np.minimum(n, idx + h)
    rc = csm[r1] - csm[idx]
    rmean = np.where(rc > 0, (csx[r1] - csx[idx]) / np.maximum(rc, 1.0), 1.0)
    zl = (lmean - 1.0) * np.sqrt(np.maximum(lc, 0.0) / var)
    zr = (rmean - 1.0) * np.sqrt(np.maximum(rc, 0.0) / var)
    gate = np.clip((np.minimum(zl, zr) - t0) / gate_w, 0.0, 1.0)
    return zc * gate


def channel_zs(token_ids, h: int = H, t0: float = T0):
    """Per-token gated-centered z for each channel. Length == len(token_ids)."""
    t = np.asarray(token_ids, dtype=np.int64)
    sg = raw_gumbel(t)
    st = raw_textseal(t)
    zg = _gated_center_z(sg, novelty_mask(t, GUMBEL_NGRAM, "v2"), THETA_GUMBEL, h, t0)
    zt = _gated_center_z(st, novelty_mask(t, TS_NGRAM, "v2"), THETA_TEXTSEAL, h, t0)
    return zg, zt


def combined_z(token_ids, h: int = H, t0: float = T0) -> np.ndarray:
    """Family-combined per-token statistic = max(gumbel z, textseal z). This is
    the `raw` value emitted for the fusion step (high on TextSeal OR Gumbel-Max
    watermarked spans, ~N(0,1) elsewhere)."""
    zg, zt = channel_zs(token_ids, h, t0)
    return np.maximum(zg, zt)
