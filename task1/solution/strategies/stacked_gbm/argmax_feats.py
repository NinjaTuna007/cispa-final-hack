"""Exact Gumbel-max / TextSeal argmax-consistency features.

Generation rule (verified in paper summary + brain_dead reproduction):
    x_t = argmax_v R_v^{1/p_v}   equivalently   argmax_v log(R_v)/p_v
with R_v = PRF(context_ngram, v, key) — fully reproducible (wm_detect's
_prf_uniform is bit-exact vs the textseal repo) — and p_v from the SAME 7B
model we have top-K candidates for (common/topk_cache/).

Under the watermark the observed token IS the argmax (mod fp16 p noise and
the top-K truncation); under H0 it is only argmax by chance (rate depends
on p). Per token and family we emit:
    am     : 1.0 if observed token attains the top-K argmax
    margin : score(observed) - max(score(other candidates))  (clipped)
TextSeal draws ONE of two keys per token (w.p. alpha) -> am/margin per key,
plus the max over keys.

All vectorized: (n, K) PRF evals per doc per key.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOLUTION_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, SOLUTION_DIR)
sys.path.insert(0, os.path.join(SOLUTION_DIR, "strategies", "textseal_gumbel"))

import wm_detect as wd  # noqa: E402
from common import data  # noqa: E402

TOPK_DIR = os.environ.get(
    "TOPK_DIR_OVERRIDE",
    os.path.join(SOLUTION_DIR, "common", "topk_cache", "Qwen2.5-7B-Instruct"))
P_FLOOR = 1e-6
R_FLOOR = 1.0 / (2 * 8191.0)     # PRF is quantized to 8191 levels
MARGIN_CLIP = 50.0


def load_topk(split):
    z = np.load(os.path.join(TOPK_DIR, f"{split}.npz"))
    ids, p = {}, {}
    for key in z.files:
        doc, kind = key.rsplit("/", 1)
        (ids if kind == "ids" else p)[doc] = z[key]
    return ids, p


def _prf_matrix(windows, cand, sk):
    """windows: (n, ngram) int64; cand: (n, K) int64 -> r (n, K) float64."""
    n, K = cand.shape
    w_rep = np.repeat(windows, K, axis=0)              # (n*K, ngram)
    r = wd._prf_uniform(w_rep, cand.reshape(-1), sk)
    return r.reshape(n, K)


def _gumbel_scores(r, p):
    return np.log(np.maximum(r, R_FLOOR)) / np.maximum(p, P_FLOOR)


def family_features(token_ids, cand_ids, cand_p, ngram, sk):
    """(am, margin) for one PRF key. Arrays aligned to token positions;
    positions < ngram get am=0.5, margin=0 (no context)."""
    t = np.asarray(token_ids, np.int64)
    n = len(t)
    am = np.full(n, 0.5)
    margin = np.zeros(n)
    if n <= ngram:
        return am, margin
    # windows for target position i (i >= ngram): t[i-ngram : i]
    m = n - ngram
    win = np.stack([t[c:c + m] for c in range(ngram)], axis=1)   # (m, ngram)
    pos = np.arange(ngram, n)
    cand = cand_ids[pos].astype(np.int64)               # (m, K)
    p = cand_p[pos].astype(np.float64)                  # (m, K)
    obs = t[pos]                                        # (m,)

    # ensure the observed token is among the candidates (append if missing)
    in_cand = (cand == obs[:, None])
    missing = ~in_cand.any(axis=1)
    if missing.any():
        # replace the lowest-p candidate slot with the observed token,
        # p taken as the min candidate p (conservative)
        idx = np.argmin(p, axis=1)
        rows = np.where(missing)[0]
        cand[rows, idx[rows]] = obs[rows]
        in_cand = (cand == obs[:, None])

    r = _prf_matrix(win, cand, sk)                      # (m, K)
    s = _gumbel_scores(r, p)                            # (m, K)
    s_obs = np.where(in_cand, s, -np.inf).max(axis=1)
    s_other = np.where(in_cand, -np.inf, s).max(axis=1)
    am[pos] = (s_obs >= s_other).astype(float)
    margin[pos] = np.clip(s_obs - s_other, -MARGIN_CLIP, MARGIN_CLIP)
    return am, margin


def doc_argmax_features(token_ids, cand_ids, cand_p):
    """Returns dict of per-token arrays for gumbel + textseal keys."""
    am_g, mg_g = family_features(token_ids, cand_ids, cand_p,
                                 wd.GUMBEL_NGRAM, wd.GUMBEL_KEY)
    am_a, mg_a = family_features(token_ids, cand_ids, cand_p,
                                 wd.TS_NGRAM, wd.TS_KEY_A)
    am_b, mg_b = family_features(token_ids, cand_ids, cand_p,
                                 wd.TS_NGRAM, wd.TS_KEY_B)
    am_ts = np.maximum(am_a, am_b)
    mg_ts = np.maximum(mg_a, mg_b)
    return dict(am_g=am_g, mg_g=mg_g, am_ts=am_ts, mg_ts=mg_ts,
                am_a=am_a, am_b=am_b)


def diagnostics(split="train"):
    """Print am rates inside labeled family spans vs clean (sanity check)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "rbx", os.path.join(SOLUTION_DIR, "strategies", "hmm_posterior",
                            "run_best.py"))
    rbx = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rbx)
    k2x, hmmx = rbx.k2, rbx.hmm

    rows, obs_list = k2x.load_split2(split)
    ids_map, p_map = load_topk(split)
    pools = {}
    for r, o in zip(rows, obs_list):
        d = r["document_id"]
        f = doc_argmax_features(r["token_ids"], ids_map[d], p_map[d])
        y = np.asarray(r["labels"], int)
        for (i, j) in hmmx.spans_of(y):
            fam = hmmx.assign_family(o, i, j)
            g = pools.setdefault(fam, dict(am_g=[], am_ts=[], mg_g=[]))
            g["am_g"].append(f["am_g"][i:j])
            g["am_ts"].append(f["am_ts"][i:j])
            g["mg_g"].append(f["mg_g"][i:j])
        g = pools.setdefault("clean", dict(am_g=[], am_ts=[], mg_g=[]))
        g["am_g"].append(f["am_g"][y == 0])
        g["am_ts"].append(f["am_ts"][y == 0])
        g["mg_g"].append(f["mg_g"][y == 0])
    print(f"[{split}] argmax-consistency rates:")
    for fam, g in sorted(pools.items()):
        ag = np.concatenate(g["am_g"]); at = np.concatenate(g["am_ts"])
        mg = np.concatenate(g["mg_g"])
        print(f"  {fam:9s} n={len(ag):6d}  am_g {ag.mean():.3f}  "
              f"am_ts {at.mean():.3f}  mg_g med {np.median(mg):+.2f}")


if __name__ == "__main__":
    diagnostics("train")
