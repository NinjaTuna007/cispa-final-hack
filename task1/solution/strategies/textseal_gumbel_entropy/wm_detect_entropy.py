"""Entropy-WEIGHTED per-token watermark detection (TextSeal + Gumbel-Max).

Builds directly on the original `strategies/textseal_gumbel/wm_detect.py`: it
reuses that module's *exact*, verified PRF (`raw_gumbel`, `raw_textseal`), the
global dedup (`novelty_mask`), and the H0 variances. The ONLY change is the
windowed statistic in `_gated_center_z`: instead of an unweighted mean of the
per-token scores over novel tokens, we take an **entropy-weighted** mean, so
low-entropy (predictable) tokens -- which carry ~no watermark signal even when
watermarked -- are down-weighted, and high-entropy tokens (which carry the
signal) dominate the local statistic (TextSeal, entropy-weighted detection).

Per-token entropy H_i comes from a cached Qwen2.5-0.5B proxy (same vocab as the
7B generator), loaded from `common/entropy_cache` -- NO model/GPU is touched.

--- Weighted z derivation (stays ~N(0,1) under H0) ---------------------------
Each novel token i gets weight w_i = mask_i * f(H_i) >= 0 (non-novel -> 0). The
per-token scores s_i are (under H0) iid with mean 1 and variance `var`
(var=1 for Gumbel, 0.5 for TextSeal), independent of H_i (the PRF hash is
independent of the proxy's entropy). For a window define
    WS = Σ w_i s_i,   W1 = Σ w_i,   W2 = Σ w_i^2.
The weighted mean wmean = WS/W1 has E=1 and Var = var * W2 / W1^2 under H0, so
    z = (wmean - 1) / sqrt(var * W2 / W1^2)
      = (wmean - 1) * sqrt(n_eff / var),   n_eff := W1^2 / W2   (Kish ESS).
This is ~N(0,1) under H0 for ANY fixed weights, and reduces EXACTLY to the
original unweighted z (z=(mean-1)*sqrt(count/var)) when every w_i in {0,1}.
"""
from __future__ import annotations

import os
import sys

import numpy as np

# --- reuse the verified base detector (exact PRF, dedup, constants) --------- #
_HERE = os.path.dirname(os.path.abspath(__file__))
_BASE_DIR = os.path.abspath(os.path.join(_HERE, "..", "textseal_gumbel"))
if _BASE_DIR not in sys.path:
    sys.path.insert(0, _BASE_DIR)

import wm_detect as base  # noqa: E402

# re-export the base pieces we build on (so nothing is reinvented)
raw_gumbel = base.raw_gumbel
raw_textseal = base.raw_textseal
novelty_mask = base.novelty_mask
GUMBEL_NGRAM = base.GUMBEL_NGRAM
TS_NGRAM = base.TS_NGRAM
THETA_GUMBEL = base.THETA_GUMBEL
THETA_TEXTSEAL = base.THETA_TEXTSEAL

# --- defaults (retuned on validation in _tune.py; see REPORT.md) ------------ #
H = base.H          # window half-width (26); re-swept for the weighted stat
T0 = base.T0        # edge-gate margin (0.5)
GATE_W = base.GATE_W


# --------------------------------------------------------------------------- #
#  Entropy -> per-token weight f(H)
# --------------------------------------------------------------------------- #
def token_weights(Hdoc: np.ndarray, scheme: str = "sqrt", *,
                  lo: float | None = None, hi: float | None = None,
                  gate_thr: float | None = None,
                  floor: float = 0.1) -> np.ndarray:
    """Map per-token entropy H_i -> non-negative weight f(H_i) (pre-mask).

    Scale of the returned weights is irrelevant (z is invariant to a global
    rescaling of w), so only the *shape* matters. `lo`/`hi` (an entropy range
    for the normalized schemes) and `gate_thr` (a low-entropy cutoff) are
    supplied by the caller as either per-doc or global stats.

    schemes:
      none      -> 1                          (recovers the unweighted baseline)
      sqrt      -> sqrt(H)                     (concave; TextSeal's expected best)
      sqrt_norm -> sqrt(clip((H-lo)/(hi-lo),0,1))
      linear    -> clip((H-lo)/(hi-lo), 0, 1)  (TextSeal linear normalization)
      identity  -> H
      square    -> H^2                         (super-linear)
      textseal  -> floor + (1-floor)*clip((H-lo)/(hi-lo),0,1)   (default floor 0.1)
      gate      -> 1[H >= gate_thr]            (hard low-entropy cutoff)
    """
    Hd = np.asarray(Hdoc, dtype=np.float64)
    Hpos = np.maximum(Hd, 0.0)
    if scheme == "none":
        return np.ones_like(Hd)
    if scheme == "sqrt":
        return np.sqrt(Hpos)
    if scheme == "identity":
        return Hpos
    if scheme == "square":
        return Hpos * Hpos
    if scheme == "gate":
        thr = 0.0 if gate_thr is None else gate_thr
        return (Hd >= thr).astype(np.float64)
    # normalized schemes need a range
    if lo is None or hi is None or hi <= lo:
        lo = 0.0 if lo is None else lo
        hi = lo + 1.0 if (hi is None or hi <= lo) else hi
    hn = np.clip((Hd - lo) / (hi - lo), 0.0, 1.0)
    if scheme == "sqrt_norm":
        return np.sqrt(hn)
    if scheme == "linear":
        return hn
    if scheme == "textseal":
        return floor + (1.0 - floor) * hn
    raise ValueError(f"unknown weighting scheme: {scheme!r}")


# --------------------------------------------------------------------------- #
#  Entropy-weighted, edge-gated centered z  (generalizes base._gated_center_z)
# --------------------------------------------------------------------------- #
def weighted_gated_center_z(s: np.ndarray, mask: np.ndarray, fH: np.ndarray,
                            var: float, h: int = H, t0: float = T0,
                            gate_w: float = GATE_W) -> np.ndarray:
    """Edge-aware per-token z using an entropy-weighted windowed mean.

    Identical structure to base `_gated_center_z` (centered window for the
    signal z, min of the two half-window z's as an edge gate against the
    boundary halo), but every sum is weighted by w_i = mask_i * f(H_i) and the
    window normalization uses the Kish effective count n_eff = (Σw)^2/Σw^2.
    With f(H)==1 this is byte-for-byte the original statistic.
    """
    n = s.shape[0]
    w = np.where(mask, fH, 0.0).astype(np.float64)      # w_i = mask * f(H_i)
    w = np.maximum(w, 0.0)
    x = w * s                                            # w_i * s_i
    w2 = w * w
    csx = np.concatenate([[0.0], np.cumsum(x)])
    csw = np.concatenate([[0.0], np.cumsum(w)])
    csq = np.concatenate([[0.0], np.cumsum(w2)])
    idx = np.arange(n)

    def _z(lo, hi):
        W1 = csw[hi] - csw[lo]
        W2 = csq[hi] - csq[lo]
        WS = csx[hi] - csx[lo]
        wmean = np.where(W1 > 0, WS / np.maximum(W1, 1e-12), 1.0)
        n_eff = np.where(W2 > 0, (W1 * W1) / np.maximum(W2, 1e-12), 0.0)
        return (wmean - 1.0) * np.sqrt(np.maximum(n_eff, 0.0) / var)

    # centered full window [i-h, i+h]
    lo = np.maximum(0, idx - h)
    hi = np.minimum(n, idx + h + 1)
    zc = _z(lo, hi)
    # left half [i-h+1, i] and right half [i, i+h-1]
    l0 = np.maximum(0, idx - h + 1)
    zl = _z(l0, idx + 1)
    r1 = np.minimum(n, idx + h)
    zr = _z(idx, r1)
    gate = np.clip((np.minimum(zl, zr) - t0) / gate_w, 0.0, 1.0)
    return zc * gate


# --------------------------------------------------------------------------- #
#  Full-document scoring
# --------------------------------------------------------------------------- #
def _lohi(Hdoc: np.ndarray, norm: str, plo: float, phi: float,
          g_lo: float, g_hi: float):
    """Return the (lo, hi) entropy range for normalized weight schemes."""
    if norm == "global":
        return g_lo, g_hi
    # per-doc percentiles (plo/phi in [0,100]); robust to the H long tail
    lo = float(np.percentile(Hdoc, plo)) if len(Hdoc) else 0.0
    hi = float(np.percentile(Hdoc, phi)) if len(Hdoc) else 1.0
    return lo, hi


class EntropyWeightedDetector:
    """Configured entropy-weighted TextSeal+Gumbel detector.

    entropy_map : {document_id: per-token H array} (from common.entropy).
    scheme      : weighting function name (see `token_weights`).
    norm        : 'doc' (per-document lo/hi & gate) or 'global' (split-wide).
    plo, phi    : percentiles defining the entropy range for normalized schemes.
    gate_pct    : percentile cutoff for scheme='gate'.
    h, t0       : window half-width / edge-gate margin.
    """

    def __init__(self, entropy_map, scheme: str = "sqrt", norm: str = "doc",
                 plo: float = 0.0, phi: float = 100.0, gate_pct: float = 25.0,
                 floor: float = 0.1, h: int = H, t0: float = T0,
                 gate_w: float = GATE_W):
        self.entropy = {k: np.asarray(v, dtype=np.float64)
                        for k, v in entropy_map.items()}
        self.scheme = scheme
        self.norm = norm
        self.plo, self.phi = plo, phi
        self.gate_pct = gate_pct
        self.floor = floor
        self.h, self.t0, self.gate_w = h, t0, gate_w
        # precompute global stats once (used only when norm=='global' or gate)
        if self.entropy:
            allH = np.concatenate(list(self.entropy.values()))
        else:
            allH = np.array([0.0, 1.0])
        self.g_lo = float(np.percentile(allH, plo))
        self.g_hi = float(np.percentile(allH, phi))
        self.g_gate = float(np.percentile(allH, gate_pct))

    def _weights(self, doc_id: str, n: int) -> np.ndarray:
        Hdoc = self.entropy.get(doc_id)
        if Hdoc is None:
            # no entropy for this doc -> fall back to unweighted (all ones)
            return np.ones(n, dtype=np.float64)
        if len(Hdoc) != n:                      # length guard -> safe fallback
            return np.ones(n, dtype=np.float64)
        if self.scheme == "gate":
            thr = (self.g_gate if self.norm == "global"
                   else float(np.percentile(Hdoc, self.gate_pct)))
            return token_weights(Hdoc, "gate", gate_thr=thr)
        lo, hi = _lohi(Hdoc, self.norm, self.plo, self.phi, self.g_lo, self.g_hi)
        return token_weights(Hdoc, self.scheme, lo=lo, hi=hi, floor=self.floor)

    def channel_zs(self, token_ids, doc_id: str):
        t = np.asarray(token_ids, dtype=np.int64)
        n = t.shape[0]
        fH = self._weights(doc_id, n)
        sg = raw_gumbel(t)
        st = raw_textseal(t)
        mg = novelty_mask(t, GUMBEL_NGRAM, "v2")
        mt = novelty_mask(t, TS_NGRAM, "v2")
        zg = weighted_gated_center_z(sg, mg, fH, THETA_GUMBEL,
                                     self.h, self.t0, self.gate_w)
        zt = weighted_gated_center_z(st, mt, fH, THETA_TEXTSEAL,
                                     self.h, self.t0, self.gate_w)
        return zg, zt

    def combined_z(self, token_ids, doc_id: str) -> np.ndarray:
        """max(gumbel z, textseal z) -- the emitted `raw` statistic."""
        zg, zt = self.channel_zs(token_ids, doc_id)
        return np.maximum(zg, zt)
