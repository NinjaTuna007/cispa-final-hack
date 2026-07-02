#!/usr/bin/env python3
"""condmar member: cond HSMM + full-vocab MARGIN-BINNED channel (5 bins/key).

New channel from common/fullargmax_cache (cluster jobs 15402047-52): for
every token and key, whether the observed token is the EXACT argmax of the
Gumbel-max criterion over the whole 152k vocab (rank==0). Validation
separation (any-key): wm 0.188 vs clean 0.046 in the lowest p-bin, 0.46 vs
0.21 next — the sharpest signal yet in exactly the low/mid-p region where
recall is lost. Emission add-on per family:
  gumbel  : LLR += ln P(hit_g | wm-gumbel, pbin) / P(hit_g | clean, pbin)
  textseal: dual-key mixture ln(0.5*r_a + 0.5*r_b), r_x = per-key ratio
kgw/unigram unchanged (their argmax signal is weak/irrelevant).
Tables fit from EM-assigned spans on the fit split, 7 p-bins, Laplace 1.

Writes /tmp/hsmm_cache/condmar.pkl + scores_test_hsmm_condmar.jsonl.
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


M_EDGES = np.array([-np.inf, -60.0, -12.0, -2.0, 0.0, np.inf])
NMB = len(M_EDGES) - 1


def fam_bits(split, doc_id, n):
    """Margin bin per key (margin >= 0 == exact argmax == top bin)."""
    d = _FAM[split].get(doc_id)
    if d is None:
        return np.full((3, n), 2, np.int8)
    out = []
    for kn in ("g", "ta", "tb"):
        m = np.clip(d[f"margin_{kn}"].astype(np.float64), -3e4, 3e4)
        out.append(np.clip(np.digitize(m, M_EDGES) - 1, 0, NMB - 1))
    return np.stack(out).astype(np.int8)


def fit_rank_tables(split, rows, obs_list, P):
    """P(hit | state, pbin) for gumbel-key / ts-a / ts-b + clean; Laplace 1."""
    logA = hmm.transition_matrix(P)
    lpi = rb._log_pi(P)
    cnt = {k: np.ones((NPB, NMB)) for k in
           ["g_wm", "ta_wm", "tb_wm", "g_cl", "ta_cl", "tb_cl"]}
    for r, obs in zip(rows, obs_list):
        y = np.asarray(r["labels"], int)
        n = len(y)
        bits = fam_bits(split, r["document_id"], n)
        pb = obs["hbin"]
        cl = (y == 0)
        for ki, kn in enumerate(["g", "ta", "tb"]):
            np.add.at(cnt[f"{kn}_cl"], (pb[cl], bits[ki][cl]), 1.0)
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
    return {k: v / v.sum(axis=1, keepdims=True) for k, v in cnt.items()}


def make_patched_emission(split, tables, orig_emission):
    def emission_llr_fam(obs, P):
        L = orig_emission(obs, P)
        n = obs["n"]
        doc_id = obs.get("_doc_id")
        bits = fam_bits(split, doc_id, n)
        pb = obs["hbin"]

        def ratio(kn, mbin):
            q1 = tables[f"{kn}_wm"][pb, mbin]
            q0 = tables[f"{kn}_cl"][pb, mbin]
            return q1 / np.maximum(q0, 1e-9)

        L[:, 1] += np.log(np.maximum(ratio("g", bits[0]), 1e-8))
        r_a = ratio("ta", bits[1])
        r_b = ratio("tb", bits[2])
        L[:, 2] += np.log(np.maximum(0.5 * r_a + 0.5 * r_b, 1e-8))
        return L
    return emission_llr_fam


def load_with_ids(split):
    rows, obs_list = jx.load_split_joint(split)
    for r, o in zip(rows, obs_list):
        o["_doc_id"] = r["document_id"]
    return rows, obs_list


def main():
    for split in ("train", "validation", "test"):
        _FAM[split] = load_fam(split)

    tr_rows, tr_obs = load_with_ids("train")
    va_rows, va_obs = load_with_ids("validation")
    tr_docs = [(o, r["labels"]) for o, r in zip(tr_obs, tr_rows)]

    fitfn = jx.fit_params_joint if hasattr(jx, "fit_params_joint") else rb.em_fit
    P = fitfn(tr_docs)
    tables = fit_rank_tables("train", tr_rows, tr_obs, P)
    print("margin tables fit (NPBxNMB per key)")

    orig = hmm.emission_llr
    hmm.emission_llr = make_patched_emission("train", tables, orig)
    lcp = np.log(cpx.count_prior(tr_docs))
    ldur = np.log(hs.duration_prior(tr_docs, P))
    s_tr = hs.score_hsmm(tr_obs, P, lcp, ldur)
    hmm.emission_llr = make_patched_emission("validation", tables, orig)
    s_va = hs.score_hsmm(va_obs, P, lcp, ldur)
    hmm.emission_llr = orig
    t = hmm.pooled_tpr(s_tr, tr_rows)
    v = hmm.pooled_tpr(s_va, va_rows)
    print(f"condmar: train {t:.4f}  val {v:.4f}  "
          f"(cond member: 0.4805/0.4764)", flush=True)

    # refit on train+val -> test
    all_docs = tr_docs + [(o, r["labels"]) for o, r in zip(va_obs, va_rows)]
    P_all = fitfn(all_docs)
    tables_all = fit_rank_tables("train", tr_rows, tr_obs, P_all)
    # (tables from train only is fine; val adds little and split kwarg is per-call)
    lcp_all = np.log(cpx.count_prior(all_docs))
    ldur_all = np.log(hs.duration_prior(all_docs, P_all))
    te_rows, te_obs = load_with_ids("test")
    hmm.emission_llr = make_patched_emission("test", tables_all, orig)
    s_te = hs.score_hsmm(te_obs, P_all, lcp_all, ldur_all)
    hmm.emission_llr = orig
    with open("/tmp/hsmm_cache/condmar.pkl", "wb") as fh:
        pickle.dump((s_tr, s_va, s_te), fh)
    hmm.write_scores(te_rows, s_te,
                     os.path.join(HERE, "scores_test_hsmm_condmar.jsonl"))
    print("condmar: DONE", flush=True)


if __name__ == "__main__":
    main()
