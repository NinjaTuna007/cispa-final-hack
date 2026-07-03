"""Build the fable submission: rank-blend of
  (1) LightGBM bag5 (fit on all 180 labeled docs) + within-doc box4 smoothing
  (2) full_d16 CNN ensemble test scores (cnn_test_scores.npy from run_cnn_test.py)

final = (1-w)*rank(lgbm_box4) + w*rank(cnn),  w=0.3

Usage: .venv/bin/python build_submission.py [--w 0.3] [--out submission_fable.jsonl]
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from lab import load, load_trainval, smooth_doc, doc_slices
import lightgbm as lgb

HERE = Path(__file__).resolve().parent

LGB = dict(objective="binary", learning_rate=0.05, num_leaves=31,
           min_child_samples=200, reg_lambda=5.0, feature_fraction=0.7,
           bagging_fraction=0.7, bagging_freq=1, n_estimators=300,
           verbosity=-1, n_jobs=-1)


def rankpct(x):
    order = np.argsort(np.argsort(x, kind="mergesort"), kind="mergesort")
    return order / max(1, len(x) - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=float, default=0.3)
    ap.add_argument("--half", type=int, default=4)
    ap.add_argument("--bags", type=int, default=5)
    ap.add_argument("--out", default="submission_fable.jsonl")
    ap.add_argument("--no-cnn", action="store_true")
    args = ap.parse_args()

    X, y, g, names, doc_ids, doc_lens = load_trainval()
    Xte, yte, gte, _, te_ids, te_lens = load("test")
    print(f"train {X.shape}  test {Xte.shape}", flush=True)

    t0 = time.time()
    preds = np.zeros(len(Xte))
    for s in range(args.bags):
        p = dict(LGB); p["random_state"] = s
        clf = lgb.LGBMClassifier(**p)
        clf.fit(X, y)
        preds += clf.predict_proba(Xte)[:, 1]
        print(f"  bag {s} done [{time.time()-t0:.0f}s]", flush=True)
    preds /= args.bags
    lgbm_s = smooth_doc(preds, gte, args.half)
    np.save(HERE / "lgbm_test_scores.npy", lgbm_s)

    if args.no_cnn:
        final = rankpct(lgbm_s)
    else:
        cnn = np.load(HERE / "cnn_test_scores.npy")
        assert len(cnn) == len(lgbm_s)
        final = (1 - args.w) * rankpct(lgbm_s) + args.w * rankpct(cnn)
    final = np.clip(final, 0.0, 1.0)

    out = HERE / args.out
    slices = doc_slices(gte)
    assert len(slices) == len(te_ids) == 1320
    with open(out, "w") as fh:
        for (lo, hi), did, ln in zip(slices, te_ids, te_lens):
            assert hi - lo == ln
            scores = [round(float(v), 6) for v in final[lo:hi]]
            fh.write(json.dumps({"document_id": did, "scores": scores}) + "\n")
    print(f"wrote {out} ({out.stat().st_size/1e6:.1f}MB)", flush=True)

    sys.path.insert(0, str(HERE.parent / "dataset"))
    from task_template import validate_predictions  # type: ignore
    rows = [json.loads(l) for l in open(out)]
    test_rows = [json.loads(l) for l in open(HERE.parent / "dataset" / "test.jsonl")]
    validate_predictions(rows, test_rows)
    print("validate_predictions: PASS", flush=True)


if __name__ == "__main__":
    main()
