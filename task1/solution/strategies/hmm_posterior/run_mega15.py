#!/usr/bin/env python3
"""Mega ensemble: 3 architectures (count / cond-margin / joint-margin)
x 5 (fa, fb, em_thr) configs, z-averaged within architecture, then the
v19 weights (A:2, B:1, M2:2). Writes scores_test_mega15.jsonl + prints
train/val. Resumable: caches per-(arch,cfg) scores in /tmp/mega15_cache/.
"""
import importlib.util
import os
import pickle

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.abspath(os.path.join(HERE, "..", ".."))
import sys
sys.path.insert(0, SOL)
from common import metric  # noqa: E402

CONFIGS = [(1.5, 3.0, 0.7), (1.0, 2.0, 0.7), (2.0, 3.0, 0.7),
           (1.5, 3.0, 0.5), (2.0, 4.0, 0.5)]
CACHE = "/tmp/mega15_cache"
os.makedirs(CACHE, exist_ok=True)


def zn(sl):
    pool = np.concatenate(sl)
    return [(x - pool.mean()) / pool.std() for x in sl]


def tpr(sl, rows):
    s = np.concatenate(sl)
    y = np.concatenate([np.asarray(r["labels"], int) for r in rows])
    return metric.tpr_at_fpr(s, y, 0.001)


def load_arch(kind):
    if kind == "A":
        sp = importlib.util.spec_from_file_location(
            "rbx", os.path.join(HERE, "run_best.py"))
        mx = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(mx)
        return mx, mx.k2, mx.hmm, mx.k2.load_split2
    os.environ["V15_MIXED"] = "0"
    os.environ["V15_MODE"] = "cond" if kind == "B" else "joint"
    sp = importlib.util.spec_from_file_location(
        "jx", os.path.join(HERE, "run_argmax2.py"))
    mx = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mx)
    return mx.rb, mx.k2, mx.hmm, mx.load_split_joint


def compute_one(kind, ci):
    """Compute a single (arch, config) member and cache it. For parallel use:
    python3 run_mega15.py --only A:3"""
    fp = os.path.join(CACHE, f"{kind}_{ci}.pkl")
    if os.path.exists(fp):
        print(f"{kind} cfg{ci} already cached")
        return
    rbx, k2x, hmmx, load = load_arch(kind)
    sp2 = importlib.util.spec_from_file_location(
        "cpx", os.path.join(HERE, "ablate_countprior.py"))
    cpx = importlib.util.module_from_spec(sp2)
    sp2.loader.exec_module(cpx)
    cpx.rb, cpx.k2, cpx.hmm = rbx, k2x, hmmx
    tr_rows, tr_obs = load("train")
    va_rows, va_obs = load("validation")
    te_rows, te_obs = load("test")
    tr_docs = [(o, r["labels"]) for o, r in zip(tr_obs, tr_rows)]
    all_docs = tr_docs + [(o, r["labels"]) for o, r in zip(va_obs, va_rows)]
    fa, fb, thr = CONFIGS[ci]
    rbx.FA, rbx.FB = fa, fb
    P = rbx.em_fit(tr_docs, thr=thr)
    lcp = np.log(cpx.count_prior(tr_docs))
    s_tr = cpx.score_count(tr_obs, P, lcp)
    s_va = cpx.score_count(va_obs, P, lcp)
    P_all = rbx.em_fit(all_docs, thr=thr)
    lcp_all = np.log(cpx.count_prior(all_docs))
    s_te = cpx.score_count(te_obs, P_all, lcp_all)
    with open(fp + ".tmp", "wb") as fh:
        pickle.dump((s_tr, s_va, s_te), fh)
    os.replace(fp + ".tmp", fp)
    print(f"{kind} cfg{ci} ({fa}/{fb}/{thr}) done", flush=True)


def main():
    arch_scores = {}
    rows_ref = {}
    for kind in ("A", "B", "M2"):
        rbx, k2x, hmmx, load = load_arch(kind)
        sp2 = importlib.util.spec_from_file_location(
            "cpx", os.path.join(HERE, "ablate_countprior.py"))
        cpx = importlib.util.module_from_spec(sp2)
        sp2.loader.exec_module(cpx)
        cpx.rb, cpx.k2, cpx.hmm = rbx, k2x, hmmx
        tr_rows, tr_obs = load("train")
        va_rows, va_obs = load("validation")
        te_rows, te_obs = load("test")
        rows_ref = dict(tr=tr_rows, va=va_rows, te=te_rows)
        tr_docs = [(o, r["labels"]) for o, r in zip(tr_obs, tr_rows)]
        all_docs = tr_docs + [(o, r["labels"]) for o, r in zip(va_obs, va_rows)]
        cfgs = []
        for ci, (fa, fb, thr) in enumerate(CONFIGS):
            fp = os.path.join(CACHE, f"{kind}_{ci}.pkl")
            if os.path.exists(fp):
                with open(fp, "rb") as fh:
                    cfgs.append(pickle.load(fh))
                print(f"{kind} cfg{ci} cached", flush=True)
                continue
            rbx.FA, rbx.FB = fa, fb
            P = rbx.em_fit(tr_docs, thr=thr)
            lcp = np.log(cpx.count_prior(tr_docs))
            s_tr = cpx.score_count(tr_obs, P, lcp)
            s_va = cpx.score_count(va_obs, P, lcp)
            P_all = rbx.em_fit(all_docs, thr=thr)
            lcp_all = np.log(cpx.count_prior(all_docs))
            s_te = cpx.score_count(te_obs, P_all, lcp_all)
            entry = (s_tr, s_va, s_te)
            with open(fp, "wb") as fh:
                pickle.dump(entry, fh)
            cfgs.append(entry)
            print(f"{kind} cfg{ci} ({fa}/{fb}/{thr}) done", flush=True)
        rbx.FA, rbx.FB = 1.5, 3.0
        arch_scores[kind] = cfgs

    def arch_avg(kind, idx):
        zs = [zn(cfg[idx]) for cfg in arch_scores[kind]]
        return [np.mean([z[d] for z in zs], axis=0)
                for d in range(len(zs[0]))]

    W = {"A": 2.0, "B": 1.0, "M2": 2.0}
    blends = {}
    for label, idx in (("tr", 0), ("va", 1), ("te", 2)):
        per = {k: arch_avg(k, idx) for k in arch_scores}
        nd = len(per["A"])
        blends[label] = [
            sum(W[k] * per[k][d] for k in per) / sum(W.values())
            for d in range(nd)]
    print(f"mega15 train {tpr(blends['tr'], rows_ref['tr']):.4f}  "
          f"val {tpr(blends['va'], rows_ref['va']):.4f}  "
          f"(v19 point: 0.4209/0.4673)")

    import json
    out = os.path.join(HERE, "scores_test_mega15.jsonl")
    with open(out + ".tmp", "w") as fh:
        for r, sc in zip(rows_ref["te"], blends["te"]):
            assert len(sc) == len(r["token_ids"])
            v = np.clip(np.round((np.clip(sc, -6.0, 6.0) + 6.0) / 12.0, 6),
                        0.0, 1.0)
            fh.write(json.dumps({"document_id": r["document_id"],
                                 "scores": [float(x) for x in v]},
                                separators=(",", ":")) + "\n")
    os.replace(out + ".tmp", out)
    print(f"wrote {out}")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--only":
        kind, ci = sys.argv[2].split(":")
        compute_one(kind, int(ci))
    else:
        main()
