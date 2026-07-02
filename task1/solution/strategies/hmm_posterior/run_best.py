#!/usr/bin/env python3
"""SHIPPED BEST config, consolidated (v10). One command: python3 run_best.py

Layers on top of run.py (v4), in the order they were validated:
  v5: 2D kgw emission — p-bins x 2 g0-bins (`common/greenmass_cache/`),
      per-cell EMPIRICAL q0 from clean tokens and q1 from kgw spans.
  v7: transition scaling fa=1.5 (entry), fb=3.0 (exit) applied to the ML
      point fits AT SCORING TIME only; the prior pi is built from the
      UNSCALED entry rates (scaling pi's a_tot is the fa>1 collapse artifact).
  v8: EM span-absorption threshold 0.7 (was 0.5) — fewer, cleaner 'unknown'
      re-assignments into the emission fits.
  v9: p_obs conditioner from the 7B GENERATOR model (cluster extraction,
      `common/pobs_cache/Qwen2.5-7B-Instruct/`) instead of the 0.5B proxy —
      train +0.032/val +0.031 at 4 bins; the sharper conditioner supports
      7 quantile bins (0.5B capped at 4). fa/fb re-verified optimal under 7B.
  v10: g0 axis of the 2D kgw emission also from the 7B generator
      (`common/greenmass_cache/Qwen2.5-7B-Instruct/`) — the q0/q1 tables
      become strongly diagonal; NB_G=2 re-verified (3/4 both-splits-down).
  v11: own-token bonus computed from UNMASKED channel LLRs (novelty/dedup
      masks stay for the HMM emissions, but a repeated watermarked token
      still deserves its own ranking evidence), weight 0.15 (was masked
      0.25; {0.15 unmasked} beat {0.25 masked} and {0.35 unmasked} on both).

Honest protocol preserved: fit train-only -> report both splits vs the v10
baseline; refit train+val -> scores_test_best.jsonl.
"""
import importlib.util
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

FA, FB = 1.5, 3.0
EM_THR = 0.7
OWN_W_UNMASKED = 0.15   # v11: replaces the masked OWN_W=0.25 bonus
POBS_MODEL = "Qwen/Qwen2.5-7B-Instruct"
GMASS_MODEL = "Qwen/Qwen2.5-7B-Instruct"
N_PBINS = 7
BASE_TRAIN, BASE_VAL = 0.3894, 0.4418   # v10 (id 575, public 0.3887)

spec = importlib.util.spec_from_file_location(
    "ablate_kgw2d", os.path.join(HERE, "ablate_kgw2d.py"))
k2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(k2)
hmm = k2.hmm
assert k2.NB_G == 2
hmm.ENT_MODEL = POBS_MODEL
hmm.N_PBINS = N_PBINS
hmm.NB_H = N_PBINS
hmm._P_EDGES = None

from common import greenmass as _gm  # noqa: E402


class _Gmass7B:
    @staticmethod
    def load_greenmass(split, model_name=None):
        return _gm.load_greenmass(split, GMASS_MODEL)


k2.greenmass = _Gmass7B()
k2._G0_EDGES = None


def em_fit(doc_list, thr=EM_THR):
    """fit_params_em with a configurable absorption threshold."""
    P0 = hmm.fit_params(doc_list)
    logA = hmm.transition_matrix(P0)
    lpi = _log_pi(P0)
    orig = hmm.assign_family

    def em_assign(obs, i, j):
        fam = orig(obs, i, j)
        if fam != "unknown":
            return fam
        L = hmm.emission_llr(obs, P0)
        pf = hmm._full_posterior(L, logA, lpi)[i:j].mean(axis=0)
        k = int(np.argmax(pf[1:])) + 1
        return hmm.STATES[k] if pf[k] > thr else "unknown"

    hmm.assign_family = em_assign
    try:
        return hmm.fit_params(doc_list)
    finally:
        hmm.assign_family = orig


def _log_pi(P):
    a_tot = sum(P["a"].values())
    pi = np.array([1.0 - a_tot * 100] + [a_tot * 100 / (hmm.NF - 1)] * (hmm.NF - 1))
    pi = np.maximum(pi, 1e-6)
    return np.log(pi / pi.sum())


def bonus_llr_all(obs, P):
    """Channel LLRs WITHOUT the novelty/dedup masks, for the own-token bonus
    (v11). The masks are right for the HMM emissions (repeated ngrams carry
    no independent evidence for the POSTERIOR), but for the ranking bonus a
    repeated watermarked token still deserves its own evidence."""
    n = obs["n"]
    hb = obs["hbin"]
    L = np.zeros((n, hmm.NF))
    b = np.clip(np.digitize(obs["u_g"], hmm.U_EDGES) - 1, 0, hmm.NB_U - 1)
    L[:, 1] = np.log(P["dens_g"][hb, b])
    b = np.clip(np.digitize(obs["u_t"], hmm.U_EDGES) - 1, 0, hmm.NB_U - 1)
    L[:, 2] = np.log(P["dens_t"][hb, b])
    q1 = P["q1_kgw2d"][hb, obs["gbin"]]
    q0 = P["q0_kgw2d"][hb, obs["gbin"]]
    g = obs["g"].astype(float)
    L[:, 3] = g * np.log(q1 / q0) + (1 - g) * np.log((1 - q1) / (1 - q0))
    q1u = P["q1_uni"]
    u = obs["uni"].astype(float)
    L[:, 4] = u * np.log(q1u / 0.5) + (1 - u) * np.log((1 - q1u) / 0.5)
    return L


def score(doc_obs, P):
    Q = dict(P)
    Q["a"] = {k: min(v * FA, 0.02) for k, v in P["a"].items()}
    Q["b"] = {k: min(v * FB, 0.5) for k, v in P["b"].items()}
    logA = hmm.transition_matrix(Q)
    lpi = _log_pi(P)   # pi from UNSCALED rates
    out = []
    for obs in doc_obs:
        L = hmm.emission_llr(obs, Q)
        lo = hmm.forward_backward(L, logA, lpi)
        Lb = bonus_llr_all(obs, Q)
        out.append(lo + OWN_W_UNMASKED * Lb[:, 1:].max(axis=1))
    return out


def main():
    print(f"=== v11: 2D kgw (7B g0) + fa={FA} fb={FB} + EM thr={EM_THR} "
          f"+ {POBS_MODEL} p_obs x{N_PBINS} bins "
          f"+ unmasked own bonus w={OWN_W_UNMASKED} ===")
    tr_rows, tr_obs = k2.load_split2("train")
    va_rows, va_obs = k2.load_split2("validation")

    P_tr = em_fit([(o, r["labels"]) for o, r in zip(tr_obs, tr_rows)])
    t = hmm.pooled_tpr(score(tr_obs, P_tr), tr_rows)
    v = hmm.pooled_tpr(score(va_obs, P_tr), va_rows)
    print(f"  train {t:.4f} ({t-BASE_TRAIN:+.4f} vs v10)   "
          f"val {v:.4f} ({v-BASE_VAL:+.4f} vs v10)")

    P_all = em_fit([(o, r["labels"]) for o, r in
                    zip(tr_obs + va_obs, list(tr_rows) + list(va_rows))])
    te_rows, te_obs = k2.load_split2("test")
    s_te = score(te_obs, P_all)
    hmm.write_scores(te_rows, s_te, os.path.join(HERE, "scores_test_best.jsonl"))


if __name__ == "__main__":
    main()
