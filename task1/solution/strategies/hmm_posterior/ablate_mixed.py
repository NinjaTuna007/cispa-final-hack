#!/usr/bin/env python3
"""v12 candidate: 6th HMM state 'mixed' fit on the EM-residual UNKNOWN spans.

Diagnosis (val, v11): unknown spans = 11113 tokens (~25% of wm mass) at
recall 0.025 — the single biggest miss pool. Those spans ARE labeled
watermarked on train/val; they were excluded from family emission fits to
avoid pollution, which also means NO state models them. This adds a state
whose emissions (all four channels jointly, since the family is unknown)
are fit from exactly those tokens.

v12a (channels only): train -0.0036 / val -0.0078 — REJECTED. The residual
spans are HIGH-p (median p=0.89 vs clean 0.62): the watermark had no
sampling freedom, so the channels are silent there by construction.
v12b adds the actual signal: P-BIN OCCUPANCY. Unknown-span tokens sit in
the top p-bins far more often than clean tokens (frac p>0.9: 0.49 vs 0.34),
so the mixed state gets an occupancy LLR log(P(hbin|mixed)/P(hbin|clean))
on every token (channels stay too, they're ~0 there).

Gate: BOTH train > 0.3926 and val > 0.4426 (v11).
"""
import importlib.util
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

BASE_TRAIN, BASE_VAL = 0.3926, 0.4426   # v11 (id 586, public 0.3892)

spec = importlib.util.spec_from_file_location("rb", os.path.join(HERE, "run_best.py"))
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)
k2, hmm = rb.k2, rb.hmm

# extend the state space BEFORE any fitting (module globals, read at call time)
hmm.STATES.append("mixed")
hmm.NF = len(hmm.STATES)


def fit_with_mixed(doc_list, thr=rb.EM_THR):
    """rb.em_fit, plus mixed-state emissions from the EM-residual unknowns."""
    P0 = hmm.fit_params(doc_list)
    logA = hmm.transition_matrix(P0)
    lpi = rb._log_pi(P0)
    orig = hmm.assign_family

    def em_assign(obs, i, j):
        fam = orig(obs, i, j)
        if fam != "unknown":
            return fam
        L = emission_llr_mixed(obs, P0) if "mix" in P0 else hmm.emission_llr(obs, P0)
        pf = hmm._full_posterior(L, logA, lpi)[i:j].mean(axis=0)
        k = int(np.argmax(pf[1:])) + 1
        f = hmm.STATES[k]
        return f if (pf[k] > thr and f != "mixed") else "unknown"

    hmm.assign_family = em_assign
    try:
        P1 = hmm.fit_params(doc_list)
        # collect emission stats over the residual unknown spans
        hist_g = np.tile(hmm.U_WIDTH * 5.0, (hmm.NB_H, 1))
        hist_t = np.tile(hmm.U_WIDTH * 5.0, (hmm.NB_H, 1))
        kgw_cnt = np.ones((hmm.NB_H, k2.NB_G, 2))
        uni_cnt = np.array([2.0, 2.0])
        occ_mix = np.ones(hmm.NB_H)
        occ_clean = np.ones(hmm.NB_H)
        lens, n_spans, n_clean = [], 0, 0
        for obs, labels in doc_list:
            y = np.asarray(labels, int)
            n_clean += int((y == 0).sum())
            np.add.at(occ_clean, obs["hbin"][y == 0], 1.0)
            for (i, j) in hmm.spans_of(y):
                if em_assign(obs, i, j) != "unknown":
                    continue
                n_spans += 1
                lens.append(j - i)
                np.add.at(occ_mix, obs["hbin"][i:j], 1.0)
                hb = obs["hbin"][i:j]
                m = obs["m_g"][i:j]
                b = np.clip(np.digitize(obs["u_g"][i:j][m], hmm.U_EDGES) - 1,
                            0, hmm.NB_U - 1)
                np.add.at(hist_g, (hb[m], b), 1.0)
                m = obs["m_t"][i:j]
                b = np.clip(np.digitize(obs["u_t"][i:j][m], hmm.U_EDGES) - 1,
                            0, hmm.NB_U - 1)
                np.add.at(hist_t, (hb[m], b), 1.0)
                kk = obs["keep_k"][i:j]
                np.add.at(kgw_cnt, (hb[kk], obs["gbin"][i:j][kk],
                                    obs["g"][i:j][kk].astype(int)), 1.0)
                ku = obs["keep_u"][i:j]
                bits = obs["uni"][i:j][ku]
                uni_cnt[1] += bits.sum()
                uni_cnt[0] += len(bits) - bits.sum()
    finally:
        hmm.assign_family = orig

    eps = 1e-3
    P1["mix"] = dict(
        dens_g=(hist_g / hist_g.sum(1, keepdims=True)) / hmm.U_WIDTH[None, :],
        dens_t=(hist_t / hist_t.sum(1, keepdims=True)) / hmm.U_WIDTH[None, :],
        q1_kgw=np.clip(kgw_cnt[..., 1] / kgw_cnt.sum(-1), eps, 1 - eps),
        q1_uni=float(np.clip(uni_cnt[1] / uni_cnt.sum(), eps, 1 - eps)),
        occ_llr=np.clip(np.log((occ_mix / occ_mix.sum())
                               / (occ_clean / occ_clean.sum())), -2.0, 2.0),
    )
    P1["a"]["mixed"] = max(n_spans, 0.5) / max(n_clean, 1)
    P1["b"]["mixed"] = 1.0 / max(np.mean(lens) if lens else 100.0, 5.0)
    P1["n_spans"]["mixed"] = n_spans
    return P1


def emission_llr_mixed(obs, P):
    L = hmm.emission_llr(obs, P)   # fills cols 1-4 (v11 patched chain)
    if "mix" not in P:
        return L
    M = P["mix"]
    hb = obs["hbin"]
    lg = np.zeros(obs["n"])
    b = np.clip(np.digitize(obs["u_g"], hmm.U_EDGES) - 1, 0, hmm.NB_U - 1)
    lg += np.where(obs["m_g"], np.log(M["dens_g"][hb, b]), 0.0)
    b = np.clip(np.digitize(obs["u_t"], hmm.U_EDGES) - 1, 0, hmm.NB_U - 1)
    lg += np.where(obs["m_t"], np.log(M["dens_t"][hb, b]), 0.0)
    q1 = M["q1_kgw"][hb, obs["gbin"]]
    q0 = P["q0_kgw2d"][hb, obs["gbin"]]
    g = obs["g"].astype(float)
    lk = g * np.log(q1 / q0) + (1 - g) * np.log((1 - q1) / (1 - q0))
    lg += np.where(obs["keep_k"], lk, 0.0)
    u = obs["uni"].astype(float)
    q1u = M["q1_uni"]
    lu = u * np.log(q1u / 0.5) + (1 - u) * np.log((1 - q1u) / 0.5)
    lg += np.where(obs["keep_u"], lu, 0.0)
    lg += M["occ_llr"][hb]      # p-bin occupancy evidence (v12b)
    L[:, 5] = lg
    return L


def score_mixed(doc_obs, P):
    Q = dict(P)
    Q["a"] = {k: min(v * rb.FA, 0.02) for k, v in P["a"].items()}
    Q["b"] = {k: min(v * rb.FB, 0.5) for k, v in P["b"].items()}
    logA = hmm.transition_matrix(Q)
    lpi = rb._log_pi(P)
    out = []
    for obs in doc_obs:
        L = emission_llr_mixed(obs, Q)
        lo = hmm.forward_backward(L, logA, lpi)
        Lb = rb.bonus_llr_all(obs, Q)
        out.append(lo + rb.OWN_W_UNMASKED * Lb[:, 1:5].max(axis=1))
    return out


def main():
    print("=== v12 candidate: + 'mixed' state fit on EM-residual unknown spans ===")
    tr_rows, tr_obs = k2.load_split2("train")
    va_rows, va_obs = k2.load_split2("validation")

    P = fit_with_mixed([(o, r["labels"]) for o, r in zip(tr_obs, tr_rows)])
    print("  spans:", P["n_spans"], " a_mix=%.2e b_mix=%.3f"
          % (P["a"]["mixed"], P["b"]["mixed"]))
    t = hmm.pooled_tpr(score_mixed(tr_obs, P), tr_rows)
    v = hmm.pooled_tpr(score_mixed(va_obs, P), va_rows)
    print(f"  train {t:.4f} ({t-BASE_TRAIN:+.4f})   val {v:.4f} ({v-BASE_VAL:+.4f})")

    if t > BASE_TRAIN and v > BASE_VAL:
        print("  BOTH SPLITS UP -> refit train+val, write test scores")
        P_all = fit_with_mixed([(o, r["labels"]) for o, r in
                                zip(tr_obs + va_obs,
                                    list(tr_rows) + list(va_rows))])
        te_rows, te_obs = k2.load_split2("test")
        s_te = score_mixed(te_obs, P_all)
        hmm.write_scores(te_rows, s_te,
                         os.path.join(HERE, "scores_test_mixed.jsonl"))
    else:
        print("  gate NOT passed -> no test scores written")


if __name__ == "__main__":
    main()
