#!/usr/bin/env python3
"""condkgw member: cond-margin HSMM + EXACT KGW/unigram green-mass channel.

The missing half of condfam: condfam sharpened gumbel/textseal (states 1,2)
via the full-vocab argmax cache; the kgw/unigram states (3,4) still ride the
old emissions. New channel from the teammate's H100 cache
(strategies/friends/fable_v7/kgw_cache/{split}.npz: per-doc (n,3) fp16
[S_g, S_u, sumP_top64], official ff-anchored_minhash_prf-4 seeding):

  P(g=1 | clean, S) = S           (observed token ~ p, greens carry mass S)
  P(g=1 | kgw-wm, S) = e^d S / (e^d S + 1 - S),  d = 1.5 (2.0 for uni... 1.0)
  LLR_kgw(tok) = g*ln(p1/S) + (1-g)*ln((1-p1)/(1-S)), only at novel-4gram
  positions (ignore_repeated_ngrams=True), else 0. Same for unigram with
  d=1.0, S_u, fixed sha256-keyed mask (fraction 0.5).

g_kgw comes from strategies/kgw/_cache/green_{split}.npz (CUDA randperm —
the Philox gotcha). W_CH scales the channel.

Writes /tmp/hsmm_cache/condkgw.pkl + scores_test_hsmm_condkgw.jsonl.
"""
import hashlib
import importlib.util
import os
import pickle

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOLUTION = os.path.abspath(os.path.join(HERE, "..", ".."))
FRIENDS = os.path.join(HERE, "..", "friends", "fable_v7")
KGW_GREEN = os.path.join(HERE, "..", "kgw", "_cache")

os.environ["V15_MIXED"] = "0"
os.environ["V15_MODE"] = "cond"
sp = importlib.util.spec_from_file_location("jx", os.path.join(HERE, "run_argmax2.py"))
jx = importlib.util.module_from_spec(sp); sp.loader.exec_module(jx)
sp2 = importlib.util.spec_from_file_location("hs", os.path.join(HERE, "ablate_hsmm_menu.py"))
hs = importlib.util.module_from_spec(sp2); sp2.loader.exec_module(hs)
hs.rb, hs.k2, hs.hmm = jx.rb, jx.k2, jx.hmm
sp3 = importlib.util.spec_from_file_location("cpx", os.path.join(HERE, "ablate_countprior.py"))
cpx = importlib.util.module_from_spec(sp3); sp3.loader.exec_module(cpx)
cpx.rb, cpx.k2, cpx.hmm = jx.rb, jx.k2, jx.hmm
hs.cp = cpx
rb, hmm = jx.rb, jx.hmm

D_KGW = 1.5
D_UNI = 1.0
W_CH = float(os.environ.get("KGW_CH_W", "1.0"))


def _uni_mask(vocab=152064, key=1873092841, frac=0.5):
    def hfn(x):
        return int.from_bytes(hashlib.sha256(np.int64(x)).digest()[:4],
                              "little")
    rng = np.random.default_rng(hfn(key))
    ng = int(frac * vocab)
    m = np.array([True] * ng + [False] * (vocab - ng))
    rng.shuffle(m)
    return m


UNI_MASK = _uni_mask()


def _kgw_keep(t):
    n = len(t); keep = np.zeros(n, bool); seen = set()
    for i in range(3, n):
        ng = (t[i - 3], t[i - 2], t[i - 1], t[i])
        if ng not in seen:
            seen.add(ng); keep[i] = True
    return keep


_CH = {}   # split -> doc_id -> (llr_kgw, llr_uni) arrays


def build_channel(split, rows):
    zs = np.load(os.path.join(FRIENDS, "kgw_cache", f"{split}.npz"))
    gk_all = np.load(os.path.join(KGW_GREEN, f"green_{split}.npz"),
                     allow_pickle=True)["gs"]
    out = {}
    for r, gk in zip(rows, gk_all):
        did = r["document_id"]
        t = np.asarray(r["token_ids"], np.int64)
        n = len(t)
        F = zs[did].astype(np.float64)
        assert len(F) == n, (did, len(F), n)
        Sg = np.clip(F[:, 0], 0.005, 0.995)
        Su = np.clip(F[:, 1], 0.005, 0.995)
        g = np.asarray(gk, np.float64)
        keep = _kgw_keep(t)
        p1 = np.exp(D_KGW) * Sg / (np.exp(D_KGW) * Sg + 1 - Sg)
        llr_k = g * np.log(p1 / Sg) + (1 - g) * np.log((1 - p1) / (1 - Sg))
        llr_k[~keep] = 0.0
        gu = UNI_MASK[np.minimum(t, len(UNI_MASK) - 1)].astype(np.float64)
        pu1 = np.exp(D_UNI) * Su / (np.exp(D_UNI) * Su + 1 - Su)
        llr_u = gu * np.log(pu1 / Su) + (1 - gu) * np.log((1 - pu1) / (1 - Su))
        out[did] = (llr_k, llr_u)
    _CH[split] = out


def make_patched_emission(split, orig_emission):
    def emission_llr_kgw(obs, P):
        L = orig_emission(obs, P)
        ch = _CH[split].get(obs.get("_doc_id"))
        if ch is not None:
            L[:, 3] += W_CH * ch[0]
            L[:, 4] += W_CH * ch[1]
        return L
    return emission_llr_kgw


def load_with_ids(split):
    rows, obs_list = jx.load_split_joint(split)
    for r, o in zip(rows, obs_list):
        o["_doc_id"] = r["document_id"]
    return rows, obs_list


def main():
    tr_rows, tr_obs = load_with_ids("train")
    va_rows, va_obs = load_with_ids("validation")
    build_channel("train", tr_rows)
    build_channel("validation", va_rows)
    tr_docs = [(o, r["labels"]) for o, r in zip(tr_obs, tr_rows)]

    fitfn = jx.fit_params_joint if hasattr(jx, "fit_params_joint") else rb.em_fit
    P = fitfn(tr_docs)
    orig = hmm.emission_llr
    hmm.emission_llr = make_patched_emission("train", orig)
    lcp = np.log(cpx.count_prior(tr_docs))
    ldur = np.log(hs.duration_prior(tr_docs, P))
    s_tr = hs.score_hsmm(tr_obs, P, lcp, ldur)
    hmm.emission_llr = make_patched_emission("validation", orig)
    s_va = hs.score_hsmm(va_obs, P, lcp, ldur)
    hmm.emission_llr = orig
    t = hmm.pooled_tpr(s_tr, tr_rows)
    v = hmm.pooled_tpr(s_va, va_rows)
    print(f"condkgw (W={W_CH}): train {t:.4f}  val {v:.4f}  "
          f"(cond 0.4805/0.4764, condfam 0.4603/0.5008)", flush=True)

    all_docs = tr_docs + [(o, r["labels"]) for o, r in zip(va_obs, va_rows)]
    P_all = fitfn(all_docs)
    lcp_all = np.log(cpx.count_prior(all_docs))
    ldur_all = np.log(hs.duration_prior(all_docs, P_all))
    te_rows, te_obs = load_with_ids("test")
    build_channel("test", te_rows)
    hmm.emission_llr = make_patched_emission("test", orig)
    s_te = hs.score_hsmm(te_obs, P_all, lcp_all, ldur_all)
    hmm.emission_llr = orig
    with open("/tmp/hsmm_cache/condkgw.pkl", "wb") as fh:
        pickle.dump((s_tr, s_va, s_te), fh)
    hmm.write_scores(te_rows, s_te,
                     os.path.join(HERE, "scores_test_hsmm_condkgw.jsonl"))
    print("condkgw: DONE", flush=True)


if __name__ == "__main__":
    main()
