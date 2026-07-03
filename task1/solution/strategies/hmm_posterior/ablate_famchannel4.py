#!/usr/bin/env python3
"""condsig member: condfam + per-token-TYPE clean-hit shrinkage
("signature filtering" idea from arXiv 2606.18430, adapted to localization).

The condfam rank-0 channel fires on "observed token == exact full-vocab
Gumbel argmax". Some frequent token TYPES (punctuation, template tokens,
deterministic continuations) are argmax hits in CLEAN text far above their
p-bin's average clean rate — systematic false positives at exactly the
0.1%-FPR operating point. Fix: fit per-type clean hit-rates on the fit
split (token-level counts, well-posed unlike doc-level stacks); for types
whose clean hit-rate is significantly above the p-bin baseline, SUPPRESS
the channel bonus (bonus *= shrink factor in LLR space).

Signature set: types with >= MIN_CNT clean occurrences and clean hit-rate
>= SIG_MULT x their expected rate under the p-bin baseline (per key).
Everything else identical to ablate_famchannel.py (condfam).

Writes /tmp/hsmm_cache/condsig.pkl + scores_test_hsmm_condsig.jsonl.
"""
import glob
import importlib.util
import os
import pickle

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOLUTION = os.path.abspath(os.path.join(HERE, "..", ".."))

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

NPB = 7
MIN_CNT = 30       # min clean occurrences of a type to consider it
SIG_Z = 3.0        # binomial z of (hits - expected) must exceed this
SIG_MULT = 1.5     # and hit-rate >= this x expected rate
SHRINK = 0.25      # multiply channel LLR bonus by this for signature types


def load_fam(split):
    out = {}
    for fp in glob.glob(os.path.join(SOLUTION, "common", "fullargmax_cache",
                                     f"{split}_shard*.npz")):
        z = np.load(fp)
        for k in z.files:
            doc, kind = k.rsplit("/", 1)
            out.setdefault(doc, {})[kind] = z[k]
    if not out:
        raise FileNotFoundError(f"fullargmax cache missing for {split}")
    return out


_FAM = {}
_TOKIDS = {}   # split -> doc_id -> np.array token ids


def fam_bits(split, doc_id, n):
    d = _FAM[split].get(doc_id)
    if d is None:
        return np.zeros((3, n), np.int8)
    return np.stack([(d["rank_g"] == 0), (d["rank_ta"] == 0),
                     (d["rank_tb"] == 0)]).astype(np.int8)


def fit_rank_tables(split, rows, obs_list, P):
    """condfam tables + per-type signature sets from clean tokens."""
    logA = hmm.transition_matrix(P)
    lpi = rb._log_pi(P)
    cnt = {k: np.ones((NPB, 2)) for k in
           ["g_wm", "ta_wm", "tb_wm", "g_cl", "ta_cl", "tb_cl"]}
    # per-type clean counts: type -> [n_occ, n_hit] per key
    tc = {kn: {} for kn in ("g", "ta", "tb")}
    for r, obs in zip(rows, obs_list):
        y = np.asarray(r["labels"], int)
        n = len(y)
        bits = fam_bits(split, r["document_id"], n)
        pb = obs["hbin"]
        cl = (y == 0)
        tid = np.asarray(r["token_ids"])
        for ki, kn in enumerate(["g", "ta", "tb"]):
            np.add.at(cnt[f"{kn}_cl"], (pb[cl], bits[ki][cl]), 1.0)
            for t, b, p in zip(tid[cl], bits[ki][cl], pb[cl]):
                e = tc[kn].setdefault(int(t), [0.0, 0.0, 0.0])
                e[0] += 1.0
                e[1] += float(b)
                e[2] += float(p)  # to get the type's mean p-bin
        for (i, j) in hmm.spans_of(y):
            fam = hmm.assign_family(obs, i, j)
            if fam == "unknown":
                L5 = hmm.emission_llr(obs, P)
                pf = hmm._full_posterior(L5, logA, lpi)[i:j].mean(axis=0)
                kk = int(np.argmax(pf[1:])) + 1
                if pf[kk] <= rb.EM_THR:
                    continue
                fam = hmm.STATES[kk]
            if fam == "gumbel":
                np.add.at(cnt["g_wm"], (pb[i:j], bits[0][i:j]), 1.0)
            elif fam == "textseal":
                np.add.at(cnt["ta_wm"], (pb[i:j], bits[1][i:j]), 1.0)
                np.add.at(cnt["tb_wm"], (pb[i:j], bits[2][i:j]), 1.0)
    tables = {k: v[:, 1] / v.sum(axis=1) for k, v in cnt.items()}
    # signature sets: types hitting in clean text >> their p-bin expectation
    sigs = {}
    for kn in ("g", "ta", "tb"):
        base = tables[f"{kn}_cl"]  # clean hit-rate per p-bin
        S = set()
        n_cand = 0
        for t, (n_occ, n_hit, p_sum) in tc[kn].items():
            if n_occ < MIN_CNT:
                continue
            n_cand += 1
            exp_rate = float(np.clip(base[int(round(p_sum / n_occ))],
                                     1e-4, 1 - 1e-4))
            mu = n_occ * exp_rate
            sd = max(np.sqrt(n_occ * exp_rate * (1 - exp_rate)), 1e-6)
            if ((n_hit - mu) / sd >= SIG_Z
                    and n_hit / n_occ >= SIG_MULT * exp_rate):
                S.add(t)
        sigs[kn] = S
        print(f"  signature[{kn}]: {len(S)} types "
              f"(of {n_cand} candidates >= {MIN_CNT} occ)", flush=True)
    return tables, sigs


def make_patched_emission(split, tables, sigs, orig_emission):
    def emission_llr_fam(obs, P):
        L = orig_emission(obs, P)
        n = obs["n"]
        doc_id = obs.get("_doc_id")
        bits = fam_bits(split, doc_id, n)
        pb = obs["hbin"]
        tid = _TOKIDS[split][doc_id]

        def bonus(kn, bit):
            q1 = tables[f"{kn}_wm"][pb]
            q0 = tables[f"{kn}_cl"][pb]
            b = bit.astype(float)
            r = b * (q1 / q0) + (1 - b) * ((1 - q1) / (1 - q0))
            lg = np.log(np.maximum(r, 1e-8))
            in_sig = np.isin(tid, list(sigs[kn])) if sigs[kn] else \
                np.zeros(n, bool)
            lg[in_sig] *= SHRINK
            return lg

        L[:, 1] += bonus("g", bits[0])
        # textseal mixture: shrink each key's ratio pre-mixture via exp/log
        q = []
        for kn, bit in (("ta", bits[1]), ("tb", bits[2])):
            q.append(np.exp(bonus(kn, bit)))
        L[:, 2] += np.log(np.maximum(0.5 * q[0] + 0.5 * q[1], 1e-8))
        return L
    return emission_llr_fam


def load_with_ids(split):
    rows, obs_list = jx.load_split_joint(split)
    _TOKIDS[split] = {}
    for r, o in zip(rows, obs_list):
        o["_doc_id"] = r["document_id"]
        _TOKIDS[split][r["document_id"]] = np.asarray(r["token_ids"])
    return rows, obs_list


def main():
    for split in ("train", "validation", "test"):
        _FAM[split] = load_fam(split)

    tr_rows, tr_obs = load_with_ids("train")
    va_rows, va_obs = load_with_ids("validation")
    tr_docs = [(o, r["labels"]) for o, r in zip(tr_obs, tr_rows)]

    fitfn = jx.fit_params_joint if hasattr(jx, "fit_params_joint") else rb.em_fit
    P = fitfn(tr_docs)
    tables, sigs = fit_rank_tables("train", tr_rows, tr_obs, P)

    orig = hmm.emission_llr
    hmm.emission_llr = make_patched_emission("train", tables, sigs, orig)
    lcp = np.log(cpx.count_prior(tr_docs))
    ldur = np.log(hs.duration_prior(tr_docs, P))
    s_tr = hs.score_hsmm(tr_obs, P, lcp, ldur)
    hmm.emission_llr = make_patched_emission("validation", tables, sigs, orig)
    s_va = hs.score_hsmm(va_obs, P, lcp, ldur)
    hmm.emission_llr = orig
    t = hmm.pooled_tpr(s_tr, tr_rows)
    v = hmm.pooled_tpr(s_va, va_rows)
    print(f"condsig: train {t:.4f}  val {v:.4f}  "
          f"(condfam 0.4603/0.5008, cond 0.4805/0.4764)", flush=True)

    all_docs = tr_docs + [(o, r["labels"]) for o, r in zip(va_obs, va_rows)]
    P_all = fitfn(all_docs)
    tables_all, sigs_all = fit_rank_tables("train", tr_rows, tr_obs, P_all)
    lcp_all = np.log(cpx.count_prior(all_docs))
    ldur_all = np.log(hs.duration_prior(all_docs, P_all))
    te_rows, te_obs = load_with_ids("test")
    hmm.emission_llr = make_patched_emission("test", tables_all, sigs_all, orig)
    s_te = hs.score_hsmm(te_obs, P_all, lcp_all, ldur_all)
    hmm.emission_llr = orig
    with open("/tmp/hsmm_cache/condsig.pkl", "wb") as fh:
        pickle.dump((s_tr, s_va, s_te), fh)
    hmm.write_scores(te_rows, s_te,
                     os.path.join(HERE, "scores_test_hsmm_condsig.jsonl"))
    print("condsig: DONE", flush=True)


if __name__ == "__main__":
    main()
