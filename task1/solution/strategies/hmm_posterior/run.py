#!/usr/bin/env python3
"""HMM posterior watermark localizer — all 4 families in one probabilistic model.

WHY THIS EXISTS (2026-07-02 audit finding): the shipped window-z detector has
per-family recall {gumbel 0.46-0.57, textseal 0.28-0.42, kgw 0.000, unigram
0.000, unknown 0.000} — i.e. ~45% of watermarked tokens (KGW + unigram +
low-entropy spans) had ZERO recall, because every fusion attempt combined
z-scores with misaligned null tails (max/hinge in z-space). Measured span
emissions show the signals are strong: KGW spans have green rate 0.403 vs
0.25 null; unigram spans 0.821 vs 0.5 null (the old "RNG mismatch" verdict
was wrong — the vocab_size=152064 greenlist works).

MODEL: 5 hidden states {clean, gumbel, textseal, kgw, unigram}.
Per-token, per-channel log-likelihood-ratio (LLR) emissions vs clean:
  gumbel  : r = 1-exp(-s) is exactly U(0,1) under H0 (PRF verified bit-exact);
            wm density over r estimated as entropy-binned histograms.
  textseal: fused s ~ 0.5(E1+E2) under H0 -> exact null CDF u = 1-e^{-2s}(1+2s)
            is U(0,1); wm density over u, entropy-binned histograms.
  kgw     : Bernoulli green bit (CUDA greenlists, dedup-kept only),
            q0=0.25 vs entropy-binned q1 from KGW spans.
  unigram : Bernoulli fixed-greenlist bit (token-id first occurrence only),
            q0~0.5 vs q1 from unigram spans.
Channels are independent (different keys/hashes), so in state f only channel
f's LLR is nonzero. Non-novel/unscored tokens emit LLR 0 (neighbors carry
them via the transition structure — the principled version of windowing).
Transitions fit from labeled span counts/lengths. Output score per token =
1 - P(clean | doc) from forward-backward.

Emission fitting uses span-level family assignment (argmax of 4 independent
span z's, z>=3 else 'unknown'; 'unknown' spans are NOT used to fit emissions).

Honest protocol: fit on TRAIN only -> report val. Then refit on train+val for
the test scores (standard).
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOLUTION_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, SOLUTION_DIR)
sys.path.insert(0, os.path.join(SOLUTION_DIR, "strategies", "textseal_gumbel"))

import wm_detect as wd  # noqa: E402  (exact verified PRF)
from common import data, entropy, metric, pobs  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


kgwrun = _load("kgwrun", os.path.join(SOLUTION_DIR, "strategies", "kgw", "run.py"))
unirun = _load("unirun", os.path.join(SOLUTION_DIR, "strategies", "unigram", "run.py"))

ENT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
STATES = ["clean", "gumbel", "textseal", "kgw", "unigram"]
NF = len(STATES)
# Emission conditioning variable: per-token OBSERVED-TOKEN PROBABILITY p_i
# from the 0.5B proxy (common/pobs.py), NOT entropy. p is the sharper
# watermark-strength variable (v3 finding, +0.088 val over H-binned):
# low-p tokens had sampling freedom -> watermark acted (kgw q1=0.518 in the
# lowest p-bin); near-deterministic tokens carry ~nothing (q1=0.268).
# NOTE: the fully-analytic gumbel emission f(r|p)=(1/p)r^{(1-p)/p} was tried
# and CRATERED (train 0.069) -- proxy-p error explodes through the exponent.
# Empirical histograms conditioned on p-bin are robust to proxy error.
# Bin edges = train-split p quantiles (deterministic given the cache).
N_PBINS = 4
NB_H = N_PBINS  # (name kept from the entropy-binned version)
# u-bin edges concentrated near u->1 where gumbel/textseal discrimination lives
U_EDGES = np.array([0.0, 0.3, 0.5, 0.65, 0.78, 0.87, 0.93, 0.965, 0.985, 0.995, 1.0])
NB_U = len(U_EDGES) - 1
U_WIDTH = np.diff(U_EDGES)                # for density normalization
KGW_Q0 = 0.25                             # exact by construction (gamma)

UNI_MASK = unirun.build_green_mask(unirun.get_vocab_size(),
                                   unirun.FRACTION, unirun.WATERMARK_KEY)

# Own-token evidence bonus added to the posterior log-odds: score = logodds +
# OWN_W * max_channel_LLR(token). Recovers within-span sharpness the pure
# posterior loses (all tokens in a confident span get ~equal log-odds; the
# metric wants the individually-evidenced ones ranked higher). own_w=0.25
# lifted BOTH splits (train 0.2783->0.2804, val 0.2624->0.2688); 0.5/1.0
# traded train for val (noise) — keep the both-splits-up point.
OWN_W = 0.25
# q1 floor for the unigram channel: the train split has 0 assignable unigram
# spans, leaving the fitted q1 at 0.5 == channel dead. Measured green rate in
# unigram spans is 0.821 (0.75 after token-id dedup shrinkage); +0.0001 on
# both splits locally, kept because the public/private split will contain
# unigram spans the same way val does (~1-3% of wm mass).
UNI_Q1_FLOOR = 0.75


# --------------------------------------------------------------------------- #
#  Per-token channel observations for one doc
# --------------------------------------------------------------------------- #
def doc_observations(token_ids, g_kgw, p_doc, p_edges):
    t = np.asarray(token_ids, np.int64)
    n = len(t)
    sg = wd.raw_gumbel(t)
    st = wd.raw_textseal(t)
    mg = wd.novelty_mask(t, wd.GUMBEL_NGRAM, "v2")
    mt = wd.novelty_mask(t, wd.TS_NGRAM, "v2")
    # exact null-CDF transforms -> u uniform under H0
    u_g = 1.0 - np.exp(-sg)                          # r itself
    u_t = 1.0 - np.exp(-2.0 * st) * (1.0 + 2.0 * st)  # Gamma(2, .5) CDF
    keep_k = kgwrun.dedup_keep(token_ids)
    # unigram: score first occurrence of each token id only
    _, first_idx = np.unique(t, return_index=True)
    keep_u = np.zeros(n, dtype=bool)
    keep_u[first_idx] = True
    uni_bit = UNI_MASK[t].astype(np.int8)
    hbin = np.digitize(np.asarray(p_doc, float), p_edges) - 1
    hbin = np.clip(hbin, 0, NB_H - 1)
    return dict(n=n, u_g=u_g, u_t=u_t, m_g=mg, m_t=mt,
                g=g_kgw.astype(np.int8), keep_k=keep_k,
                uni=uni_bit, keep_u=keep_u, hbin=hbin)


def spans_of(labels):
    y = np.asarray(labels, int)
    out, i, n = [], 0, len(y)
    while i < n:
        if y[i] == 1:
            j = i
            while j < n and y[j] == 1:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def assign_family(obs, i, j):
    """Span-level family evidence: 4 independent z's; argmax if >=3 else unknown."""
    zs = {}
    m = obs["m_g"][i:j]
    s = -np.log1p(-obs["u_g"][i:j][m])
    zs["gumbel"] = (s.mean() - 1.0) * math.sqrt(len(s)) if len(s) >= 5 else 0.0
    m = obs["m_t"][i:j]
    # textseal fused s from u_t is awkward to invert; recompute z from u via mean
    # of u (uniform null mean .5, var 1/12)
    u = obs["u_t"][i:j][m]
    zs["textseal"] = (u.mean() - 0.5) / math.sqrt(1.0 / 12 / len(u)) if len(u) >= 5 else 0.0
    k = obs["keep_k"][i:j]
    if k.sum() >= 5:
        gf = obs["g"][i:j][k].mean()
        zs["kgw"] = (gf - KGW_Q0) / math.sqrt(KGW_Q0 * (1 - KGW_Q0) / k.sum())
    else:
        zs["kgw"] = 0.0
    ku = obs["keep_u"][i:j]
    if ku.sum() >= 5:
        uf = obs["uni"][i:j][ku].mean()
        zs["unigram"] = (uf - 0.5) / math.sqrt(0.25 / ku.sum())
    else:
        zs["unigram"] = 0.0
    fam = max(zs, key=zs.get)
    return fam if zs[fam] >= 3.0 else "unknown"


# --------------------------------------------------------------------------- #
#  Emission + transition fitting
# --------------------------------------------------------------------------- #
def fit_params(doc_list):
    """doc_list: [(obs, labels)] -> emission histograms + transition params."""
    # u-histograms per entropy bin for gumbel/textseal wm states.
    # Pseudocounts proportional to bin width == a uniform (null) prior of
    # total weight 10, so unseen bins shrink toward LLR 0.
    hist_g = np.tile(U_WIDTH * 10.0, (NB_H, 1))
    hist_t = np.tile(U_WIDTH * 10.0, (NB_H, 1))
    kgw_cnt = np.ones((NB_H, 2))     # [misses, hits] pseudocounts
    uni_cnt = np.array([2.0, 2.0])   # global (tiny sample), symmetric prior
    span_lens = {f: [] for f in STATES[1:]}
    n_spans = {f: 0 for f in STATES[1:]}
    n_clean_tok = 0

    for obs, labels in doc_list:
        y = np.asarray(labels, int)
        n_clean_tok += int((y == 0).sum())
        for (i, j) in spans_of(y):
            fam = assign_family(obs, i, j)
            if fam == "unknown":
                # unknown spans: don't pollute emission fits; count their length
                # toward kgw transitions weakly? -> skip entirely (conservative)
                continue
            n_spans[fam] += 1
            span_lens[fam].append(j - i)
            hb = obs["hbin"][i:j]
            if fam == "gumbel":
                m = obs["m_g"][i:j]
                b = np.clip(np.digitize(obs["u_g"][i:j][m], U_EDGES) - 1, 0, NB_U - 1)
                np.add.at(hist_g, (hb[m], b), 1.0)
            elif fam == "textseal":
                m = obs["m_t"][i:j]
                b = np.clip(np.digitize(obs["u_t"][i:j][m], U_EDGES) - 1, 0, NB_U - 1)
                np.add.at(hist_t, (hb[m], b), 1.0)
            elif fam == "kgw":
                k = obs["keep_k"][i:j]
                np.add.at(kgw_cnt, (hb[k], obs["g"][i:j][k].astype(int)), 1.0)
            elif fam == "unigram":
                ku = obs["keep_u"][i:j]
                bits = obs["uni"][i:j][ku]
                uni_cnt[1] += bits.sum()
                uni_cnt[0] += len(bits) - bits.sum()

    # normalize histograms to densities over u (uniform null -> density 1)
    dens_g = (hist_g / hist_g.sum(axis=1, keepdims=True)) / U_WIDTH[None, :]
    dens_t = (hist_t / hist_t.sum(axis=1, keepdims=True)) / U_WIDTH[None, :]
    q1_kgw = kgw_cnt[:, 1] / kgw_cnt.sum(axis=1)
    q1_uni = max(uni_cnt[1] / uni_cnt.sum(), UNI_Q1_FLOOR)

    # transitions: clean -> fam ; fam -> clean
    total_spans = sum(n_spans.values())
    a = {}
    for f in STATES[1:]:
        # ensure every family reachable even if unseen (floor)
        a[f] = max(n_spans[f], 0.5) / max(n_clean_tok, 1)
    b = {}
    for f in STATES[1:]:
        mean_len = np.mean(span_lens[f]) if span_lens[f] else 100.0
        b[f] = 1.0 / max(mean_len, 5.0)
    return dict(dens_g=dens_g, dens_t=dens_t, q1_kgw=q1_kgw, q1_uni=q1_uni,
                a=a, b=b, n_spans=n_spans,
                mean_len={f: (np.mean(span_lens[f]) if span_lens[f] else None)
                          for f in STATES[1:]})


# --------------------------------------------------------------------------- #
#  Emission LLR matrix + forward-backward
# --------------------------------------------------------------------------- #
def emission_llr(obs, P):
    """(n, NF) log emission ratios vs clean (clean column = 0)."""
    n = obs["n"]
    L = np.zeros((n, NF))
    hb = obs["hbin"]
    # gumbel
    m = obs["m_g"]
    b = np.clip(np.digitize(obs["u_g"], U_EDGES) - 1, 0, NB_U - 1)
    lg = np.log(P["dens_g"][hb, b])
    L[:, 1] = np.where(m, lg, 0.0)
    # textseal
    m = obs["m_t"]
    b = np.clip(np.digitize(obs["u_t"], U_EDGES) - 1, 0, NB_U - 1)
    lt = np.log(P["dens_t"][hb, b])
    L[:, 2] = np.where(m, lt, 0.0)
    # kgw
    q1 = P["q1_kgw"][hb]
    g = obs["g"].astype(float)
    lk = g * np.log(q1 / KGW_Q0) + (1 - g) * np.log((1 - q1) / (1 - KGW_Q0))
    L[:, 3] = np.where(obs["keep_k"], lk, 0.0)
    # unigram (q0 = 0.5 exactly: fraction=0.5 partition, hash-random vs vocab)
    q1u = P["q1_uni"]
    u = obs["uni"].astype(float)
    lu = u * np.log(q1u / 0.5) + (1 - u) * np.log((1 - q1u) / 0.5)
    L[:, 4] = np.where(obs["keep_u"], lu, 0.0)
    return L


def _full_posterior(L, logA, log_pi):
    n = L.shape[0]
    la = np.empty((n, NF)); la[0] = log_pi + L[0]
    for i in range(1, n):
        la[i] = L[i] + _logsumexp_cols(la[i - 1][:, None] + logA)
    lb = np.zeros((n, NF))
    for i in range(n - 2, -1, -1):
        lb[i] = _logsumexp_rows(logA + (L[i + 1] + lb[i + 1])[None, :])
    lp = la + lb
    lp -= lp.max(axis=1, keepdims=True)
    p = np.exp(lp)
    p /= p.sum(axis=1, keepdims=True)
    return p


def fit_params_em(doc_list):
    """One EM iteration: fit, then re-assign 'unknown' spans to the family
    whose mean posterior over the span exceeds 0.5 (the span-z assignment
    misses low-signal spans, e.g. low-p KGW: 20 of the 35 absorbed spans on
    train were KGW), then refit including them.
    train 0.2989->0.3015, val 0.3558->0.3718 (both splits up)."""
    P0 = fit_params(doc_list)
    logA = transition_matrix(P0)
    a_tot = sum(P0["a"].values())
    pi = np.array([1.0 - a_tot * 100] + [a_tot * 100 / (NF - 1)] * (NF - 1))
    pi = np.maximum(pi, 1e-6); pi /= pi.sum()
    lpi = np.log(pi)

    global assign_family
    orig = assign_family

    def em_assign(obs, i, j):
        fam = orig(obs, i, j)
        if fam != "unknown":
            return fam
        L = emission_llr(obs, P0)
        pf = _full_posterior(L, logA, lpi)[i:j].mean(axis=0)
        k = int(np.argmax(pf[1:])) + 1
        return STATES[k] if pf[k] > 0.5 else "unknown"

    assign_family = em_assign
    try:
        P1 = fit_params(doc_list)
    finally:
        assign_family = orig
    return P1


def transition_matrix(P):
    A = np.zeros((NF, NF))
    a_tot = sum(P["a"].values())
    A[0, 0] = 1.0 - a_tot
    for fi, f in enumerate(STATES[1:], start=1):
        A[0, fi] = P["a"][f]
        A[fi, 0] = P["b"][f]
        A[fi, fi] = 1.0 - P["b"][f]
    return np.log(np.maximum(A, 1e-300))


def forward_backward(L, logA, log_pi):
    """Returns per-token LOG-ODDS of watermarked vs clean:
    logsumexp(lp[wm states]) - lp[clean]. Log-odds (not probability) because
    the metric is rank-based and posterior probabilities saturate at 1.0 over
    confident spans, flattening exactly the ranking the tail-FPR metric needs."""
    n = L.shape[0]
    la = np.empty((n, NF))
    la[0] = log_pi + L[0]
    for i in range(1, n):
        m = la[i - 1][:, None] + logA           # (from, to)
        la[i] = L[i] + _logsumexp_cols(m)
    lb = np.zeros((n, NF))
    for i in range(n - 2, -1, -1):
        m = logA + (L[i + 1] + lb[i + 1])[None, :]
        lb[i] = _logsumexp_rows(m)
    lp = la + lb
    lp -= lp.max(axis=1, keepdims=True)
    lo_wm = _logsumexp_rows(lp[:, 1:])
    return lo_wm - lp[:, 0]


def _logsumexp_cols(m):
    mx = m.max(axis=0)
    return mx + np.log(np.exp(m - mx[None, :]).sum(axis=0))


def _logsumexp_rows(m):
    mx = m.max(axis=1)
    return mx + np.log(np.exp(m - mx[:, None]).sum(axis=1))


def score_docs(doc_obs, P):
    logA = transition_matrix(P)
    a_tot = sum(P["a"].values())
    # stationary-ish prior: mostly clean
    pi = np.array([1.0 - a_tot * 100] + [a_tot * 100 / (NF - 1)] * (NF - 1))
    pi = np.maximum(pi, 1e-6)
    pi /= pi.sum()
    log_pi = np.log(pi)
    out = []
    for obs in doc_obs:
        L = emission_llr(obs, P)
        lo = forward_backward(L, logA, log_pi)
        if OWN_W > 0.0:
            lo = lo + OWN_W * L[:, 1:].max(axis=1)
        out.append(lo)
    return out


# --------------------------------------------------------------------------- #
_P_EDGES = None


def p_edges():
    """Quantile bin edges for p_obs, fit ONCE on the train split (deterministic)."""
    global _P_EDGES
    if _P_EDGES is None:
        rows = data.load("train")
        pob = pobs.load_pobs("train", ENT_MODEL)
        allp = np.concatenate([pob[r["document_id"]] for r in rows])
        qs = np.linspace(0.0, 1.0, N_PBINS + 1)
        _P_EDGES = np.quantile(allp, qs)
    return _P_EDGES


def load_split(split):
    rows, gs = kgwrun.green_bits_for_split(split)
    pob = pobs.load_pobs(split, ENT_MODEL)
    edges = p_edges()
    obs = [doc_observations(r["token_ids"], g,
                            pob.get(r["document_id"], np.ones(len(r["token_ids"]))),
                            edges)
           for r, g in zip(rows, gs)]
    return rows, obs


def pooled_tpr(scores_list, rows):
    s = np.concatenate(scores_list)
    y = np.concatenate([np.asarray(r["labels"], int) for r in rows])
    return metric.tpr_at_fpr(s, y, 0.001)


def write_scores(rows, scores_list, out_path):
    """Log-odds -> [0,1] by clipping to [-30,30] and linear rescale. Strictly
    monotone (rank-preserving) and keeps ~6e-5 log-odds resolution at 6dp,
    unlike a sigmoid, which collapses the confident tails to 0/1."""
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for r, sc in zip(rows, scores_list):
            n = len(r["token_ids"])
            assert len(sc) == n
            v = np.round((np.clip(sc, -30.0, 30.0) + 30.0) / 60.0, 6)
            v = np.clip(v, 0.0, 1.0)
            fh.write(json.dumps({"document_id": r["document_id"],
                                 "scores": [float(x) for x in v]},
                                separators=(",", ":")) + "\n")
    os.replace(tmp, out_path)
    print(f"  wrote {out_path} ({len(rows)} docs)")


def main():
    print("loading train/validation ...")
    tr_rows, tr_obs = load_split("train")
    va_rows, va_obs = load_split("validation")

    print("fit on TRAIN only -> honest val eval")
    P_tr = fit_params_em([(o, r["labels"]) for o, r in zip(tr_obs, tr_rows)])
    print("  spans used:", P_tr["n_spans"], " mean_len:",
          {k: (round(v) if v else None) for k, v in P_tr["mean_len"].items()})
    print("  kgw q1 per H-bin:", np.round(P_tr["q1_kgw"], 3),
          " uni q1:", round(P_tr["q1_uni"], 3))
    s_tr = score_docs(tr_obs, P_tr)
    s_va = score_docs(va_obs, P_tr)
    tpr_tr = pooled_tpr(s_tr, tr_rows)
    tpr_va = pooled_tpr(s_va, va_rows)
    print(f"  train TPR@0.1%FPR = {tpr_tr:.4f}   (window-multiscale baseline 0.2113)")
    print(f"  val   TPR@0.1%FPR = {tpr_va:.4f}   (window-multiscale baseline 0.2805)")

    print("refit on train+val -> test scores")
    P_all = fit_params_em([(o, r["labels"]) for o, r in
                        zip(tr_obs + va_obs, list(tr_rows) + list(va_rows))])
    s_va2 = score_docs(va_obs, P_all)
    print(f"  val (in-sample, refit) = {pooled_tpr(s_va2, va_rows):.4f}")
    write_scores(va_rows, s_va2, os.path.join(HERE, "scores_validation.jsonl"))

    te_rows, te_obs = load_split("test")
    s_te = score_docs(te_obs, P_all)
    write_scores(te_rows, s_te, os.path.join(HERE, "scores_test.jsonl"))
    print("done.")


if __name__ == "__main__":
    main()
