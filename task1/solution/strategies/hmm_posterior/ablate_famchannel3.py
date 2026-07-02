#!/usr/bin/env python3
"""condrank member: cond HSMM + full-vocab EXACT-RANK-BIN channel.

Agenda #2 of the 2026-07-03 handoff: condfam used only the rank-0 BIT;
condmar's margin bins didn't transfer. This uses exact-rank bins
{0}, {1-3}, {4-20}, {21+} per key — rank is scale-free (better calibrated
across docs than margins). Emission add-on per family:
  gumbel  : LLR += ln P(bin_g | wm-gumbel, pbin) / P(bin_g | clean, pbin)
  textseal: dual-key mixture ln(0.5*r_a + 0.5*r_b)
Tables from EM-assigned spans, 7 p-bins, Laplace 1 (condfam pattern).

Writes /tmp/hsmm_cache/condrank.pkl + scores_test_hsmm_condrank.jsonl.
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
R_EDGES = np.array([0, 1, 4, 21, 1 << 30])  # bins {0}, {1-3}, {4-20}, {21+}
NRB = len(R_EDGES) - 1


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


def fam_bits(split, doc_id, n):
    d = _FAM[split].get(doc_id)
    if d is None:
        return None
    out = []
    for kn in ("g", "ta", "tb"):
        r = d[f"rank_{kn}"].astype(np.int64)
        out.append(np.clip(np.digitize(r, R_EDGES) - 1, 0, NRB - 1))
    return np.stack(out).astype(np.int8)


def fit_rank_tables(split, rows, obs_list, P):
    logA = hmm.transition_matrix(P)
    lpi = rb._log_pi(P)
    cnt = {k: np.ones((NPB, NRB)) for k in
           ["g_wm", "ta_wm", "tb_wm", "g_cl", "ta_cl", "tb_cl"]}
    for r, obs in zip(rows, obs_list):
        y = np.asarray(r["labels"], int)
        n = len(y)
        bits = fam_bits(split, r["document_id"], n)
        if bits is None:
            continue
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
        bits = fam_bits(split, obs.get("_doc_id"), n)
        if bits is None:
            return L
        pb = obs["hbin"]

        def ratio(kn, rbin):
            q1 = tables[f"{kn}_wm"][pb, rbin]
            q0 = tables[f"{kn}_cl"][pb, rbin]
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
    print("rank-bin tables (per p-bin, bins {0},{1-3},{4-20},{21+}):")
    for k in ["g_wm", "g_cl"]:
        print(f"  {k}:\n", np.round(tables[k], 3))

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
    print(f"condrank: train {t:.4f}  val {v:.4f}  "
          f"(cond 0.4805/0.4764, condfam 0.4603/0.5008)", flush=True)

    all_docs = tr_docs + [(o, r["labels"]) for o, r in zip(va_obs, va_rows)]
    P_all = fitfn(all_docs)
    tables_all = fit_rank_tables("train", tr_rows, tr_obs, P_all)
    lcp_all = np.log(cpx.count_prior(all_docs))
    ldur_all = np.log(hs.duration_prior(all_docs, P_all))
    te_rows, te_obs = load_with_ids("test")
    hmm.emission_llr = make_patched_emission("test", tables_all, orig)
    s_te = hs.score_hsmm(te_obs, P_all, lcp_all, ldur_all)
    hmm.emission_llr = orig
    with open("/tmp/hsmm_cache/condrank.pkl", "wb") as fh:
        pickle.dump((s_tr, s_va, s_te), fh)
    hmm.write_scores(te_rows, s_te,
                     os.path.join(HERE, "scores_test_hsmm_condrank.jsonl"))
    print("condrank: DONE", flush=True)


if __name__ == "__main__":
    main()
