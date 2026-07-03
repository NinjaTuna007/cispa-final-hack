"""v3 submission: bag5 LightGBM on [67 base + emp-LLR + argmax-match] features,
tables fitted on all 180 labeled docs, box4 smoothing, optional CNN rank-blend.

Usage: .venv/bin/python build_v3.py [--w 0.0] [--out submission_fable_v3.jsonl]
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from lab import load, load_trainval, smooth_doc, doc_slices, tpr_at_fpr
import lightgbm as lgb
import emp_llr, argmax_llr, kgw_llr

HERE = Path(__file__).resolve().parent

LGB = dict(objective="binary", learning_rate=0.05, num_leaves=31,
           min_child_samples=200, reg_lambda=5.0, feature_fraction=0.7,
           bagging_fraction=0.7, bagging_freq=1, n_estimators=300,
           verbosity=-1, n_jobs=-1)


def rankpct(x):
    order = np.argsort(np.argsort(x, kind="mergesort"), kind="mergesort")
    return order / max(1, len(x) - 1)


def merge_test_shards():
    dst = HERE / "argmax_cache" / "test.npz"
    if dst.exists():
        return
    shards = sorted((HERE / "argmax_cache").glob("test_shard*.npz"))
    assert shards, "no test shards yet"
    merged = {}
    for s in shards:
        z = np.load(s)
        merged.update({k: z[k] for k in z.files})
    np.savez_compressed(dst, **merged)
    print(f"merged {len(shards)} shards -> {dst} ({len(merged)} docs)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=float, default=0.15)   # CNN blend weight
    ap.add_argument("--half", type=int, default=4)
    ap.add_argument("--bags", type=int, default=5)
    ap.add_argument("--out", default="submission_fable_v4.jsonl")
    args = ap.parse_args()

    merge_test_shards()

    X, y, g, names, doc_ids, doc_lens = load_trainval()
    Xte, yte, gte, _, te_ids, te_lens = load("test")

    print("building emp/argmax features (tables fit on all 180)...", flush=True)
    DOCS = emp_llr.load_docs("train") + emp_llr.load_docs("validation")
    split_of = {d["id"]: ("train" if d["id"].startswith("train") else "validation")
                for d in DOCS}
    argmax_llr.attach_argmax(DOCS, split_of)
    Tg, Tt, kgw = emp_llr.fit_tables(DOCS)
    tabs = argmax_llr.fit_match_tables(DOCS)
    kgw_llr.attach_kgw_mass(DOCS, split_of)
    Xe, ecols = emp_llr.build_matrix(DOCS, Tg, Tt, kgw=kgw)
    Xm, mcols = argmax_llr.build_matrix(DOCS, tabs)
    Xk, kcols = kgw_llr.build_matrix(DOCS)
    Xfull = np.concatenate([X, Xe, Xm, Xk], 1)
    print(f"train X {Xfull.shape}", flush=True)

    TDOCS = emp_llr.load_docs("test")
    argmax_llr.attach_argmax(TDOCS, {d["id"]: "test" for d in TDOCS})
    kgw_llr.attach_kgw_mass(TDOCS, {d["id"]: "test" for d in TDOCS})
    Xe_t, _ = emp_llr.build_matrix(TDOCS, Tg, Tt, kgw=kgw, cols=ecols)
    Xm_t, _ = argmax_llr.build_matrix(TDOCS, tabs, cols=mcols)
    Xk_t, _ = kgw_llr.build_matrix(TDOCS, cols=kcols)
    Xte_full = np.concatenate([Xte, Xe_t, Xm_t, Xk_t], 1)
    # doc order check
    assert [d["id"] for d in TDOCS] == list(te_ids)
    print(f"test X {Xte_full.shape}", flush=True)

    t0 = time.time()
    preds = np.zeros(len(Xte_full))
    for s in range(args.bags):
        p = dict(LGB); p["random_state"] = s
        clf = lgb.LGBMClassifier(**p)
        clf.fit(Xfull, y)
        preds += clf.predict_proba(Xte_full)[:, 1]
        print(f"  bag {s} [{time.time()-t0:.0f}s]", flush=True)
    preds /= args.bags
    sm = smooth_doc(preds, gte, args.half)
    np.save(HERE / "v4_test_scores.npy", sm)

    if args.w > 0:
        cnn = np.load(HERE / "cnn_test_scores.npy")
        final = (1 - args.w) * rankpct(sm) + args.w * rankpct(cnn)
    else:
        final = sm
    final = np.clip(final, 0.0, 1.0)

    out = HERE / args.out
    slices = doc_slices(gte)
    with open(out, "w") as fh:
        for (lo, hi), did, ln in zip(slices, te_ids, te_lens):
            assert hi - lo == ln
            fh.write(json.dumps({"document_id": did,
                                 "scores": [round(float(v), 6) for v in final[lo:hi]]}) + "\n")
    print(f"wrote {out} ({out.stat().st_size/1e6:.1f}MB)", flush=True)

    sys.path.insert(0, str(HERE.parent / "dataset"))
    from task_template import validate_predictions  # type: ignore
    rows = [json.loads(l) for l in open(out)]
    test_rows = [json.loads(l) for l in open(HERE.parent / "dataset" / "test.jsonl")]
    validate_predictions(rows, test_rows)
    print("validate_predictions: PASS", flush=True)


if __name__ == "__main__":
    main()
