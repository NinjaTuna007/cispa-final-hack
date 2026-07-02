#!/usr/bin/env python3
"""Token-level supervised stacker for task1 (hog-wild edition).

Instead of trusting one detector family or a naive max-fusion, fit a per-token
classifier on RICH features from every signal we have:

  - entropy-weighted z: combined, gumbel-only, textseal-only (0.5B proxy, H=22)
  - kgw green z (CUDA-correct)
  - proxy entropy H and sqrt(H)
  - relative position in doc
  - optional: unigram raw (usually down-weighted)

Evaluation: grouped 5-fold CV over *documents* on train+val pooled (180 docs),
reporting pooled TPR@0.1%FPR. Refit on all labeled data for test submission.

This is the "token based thing" -- learn which detector fires on which token.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOLUTION = HERE.parents[1]
STRAT = HERE.parents[0]
sys.path.insert(0, str(SOLUTION))
sys.path.insert(0, str(STRAT / "textseal_gumbel_entropy"))

from common import data, metric, entropy  # noqa: E402
import wm_detect_entropy as we  # noqa: E402

TARGET_FPR = 0.001
ENT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"  # best PUBLIC config (id 49)
H_WIN = 22
T0 = 0.5
TIEBREAK = 1e-6

try:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    HAVE_SK = True
except ImportError:
    HAVE_SK = False


def _load_raw_jsonl(fam: str, split: str) -> dict[str, np.ndarray]:
    p = STRAT / fam / f"scores_{split}.jsonl"
    out = {}
    if not p.is_file():
        return out
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                out[r["document_id"]] = np.asarray(r["raw"], dtype=float)
    return out


def build_doc_features(row, ent_map, kgw_map, uni_map):
    """Per-token feature matrix for one document. Returns (X, y_or_None)."""
    tid = row["token_ids"]
    did = row["document_id"]
    n = len(tid)
    Hdoc = ent_map.get(did)
    if Hdoc is None or len(Hdoc) != n:
        Hdoc = np.zeros(n)
    else:
        Hdoc = np.asarray(Hdoc, float)
    fH = np.sqrt(np.maximum(Hdoc, 0.0))

    det = we.EntropyWeightedDetector({did: Hdoc}, scheme="sqrt", norm="doc", h=H_WIN, t0=T0)
    zg, zt = det.channel_zs(tid, did)
    zc = np.maximum(zg, zt)

    kg = kgw_map.get(did)
    if kg is None or len(kg) != n:
        kg = np.zeros(n)
    ug = uni_map.get(did)
    if ug is None or len(ug) != n:
        ug = np.zeros(n)

    relpos = np.arange(n, dtype=float) / max(n - 1, 1)

    # local context: centered rolling mean of zc over 21 tokens (cheap)
    cs = np.concatenate([[0.0], np.cumsum(zc)])
    hloc = 10
    idx = np.arange(n)
    lo = np.maximum(0, idx - hloc)
    hi = np.minimum(n, idx + hloc + 1)
    zc_roll = (cs[hi] - cs[lo]) / np.maximum(hi - lo, 1)

    X = np.column_stack([
        zc, zg, zt, kg, ug,           # detector channels
        Hdoc, fH,                      # entropy proxy
        relpos, zc_roll,               # position + local context
        zc * fH,                       # interaction: entropy-modulated combined z
        np.maximum(kg, 0) * (zc <= 0.5),  # kgw rescue when tg silent
    ])
    y = np.asarray(row["labels"], int) if "labels" in row else None
    return X, y, zc


def load_split(split: str):
    rows = data.load(split)
    ent = entropy.load_entropy(split, ENT_MODEL)
    kgw = _load_raw_jsonl("kgw", split)
    uni = _load_raw_jsonl("unigram", split)
    docs = []
    for r in rows:
        X, y, zc = build_doc_features(r, ent, kgw, uni)
        docs.append(dict(document_id=r["document_id"], X=X, y=y, zc=zc, n=len(X)))
    return docs


FEAT_NAMES = [
    "zc", "zg", "zt", "kgw", "unigram", "H", "sqrtH", "relpos", "zc_roll",
    "zc_x_sqrtH", "kgw_rescue",
]


def grouped_cv(make_model, docs, k=5, seeds=(0, 1, 2)):
    n = len(docs)
    per = []
    for seed in seeds:
        perm = np.random.RandomState(seed).permutation(n)
        folds = np.array_split(perm, k)
        ps, py = [], []
        for te in folds:
            te = list(te)
            tr = [i for i in range(n) if i not in te]
            m = make_model().fit(docs, tr)
            for i in te:
                p = m.predict(docs[i])
                ps.append(p)
                py.append(docs[i]["y"])
        s = np.concatenate(ps)
        y = np.concatenate(py)
        per.append(metric.tpr_at_fpr(s, y, TARGET_FPR))
    return float(np.mean(per)), float(np.std(per))


class HistStacker:
    def __init__(self, **kw):
        self.kw = dict(max_iter=300, max_depth=4, learning_rate=0.08,
                       l2_regularization=0.5, min_samples_leaf=100,
                       class_weight="balanced", random_state=0)
        self.kw.update(kw)

    def fit(self, docs, tr):
        X = np.concatenate([docs[i]["X"] for i in tr])
        y = np.concatenate([docs[i]["y"] for i in tr])
        mono = [1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1]  # unigram/H free
        self.clf = HistGradientBoostingClassifier(monotonic_cst=mono, **self.kw)
        self.clf.fit(X, y)
        return self

    def predict(self, doc):
        p = self.clf.predict_proba(doc["X"])[:, 1]
        return p + TIEBREAK * doc["zc"]


class LogRegStacker:
    def fit(self, docs, tr):
        X = np.concatenate([docs[i]["X"] for i in tr])
        y = np.concatenate([docs[i]["y"] for i in tr])
        mu, sd = X.mean(0), X.std(0) + 1e-9
        self.mu, self.sd = mu, sd
        self.clf = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced")
        self.clf.fit((X - mu) / sd, y)
        return self

    def predict(self, doc):
        Xs = (doc["X"] - self.mu) / self.sd
        p = self.clf.predict_proba(Xs)[:, 1]
        return p + TIEBREAK * doc["zc"]


class OracleZC:
    """Control: entropy-weighted combined z alone (rank -> prob)."""
    def fit(self, docs, tr):
        return self

    def predict(self, doc):
        return doc["zc"].copy()


def rank_to_unit(scores):
    r = np.argsort(np.argsort(scores)).astype(float)
    return r / max(len(r) - 1, 1)


def eval_insample(docs, model_factory):
    m = model_factory().fit(docs, list(range(len(docs))))
    s = np.concatenate([m.predict(d) for d in docs])
    y = np.concatenate([d["y"] for d in docs])
    return metric.tpr_at_fpr(s, y, TARGET_FPR)


def build_submission(model_factory, out_path=None):
    labeled = load_split("train") + load_split("validation")
    test_rows = data.load("test")
    ent_te = entropy.load_entropy("test", ENT_MODEL)
    kgw_te = _load_raw_jsonl("kgw", "test")
    uni_te = _load_raw_jsonl("unigram", "test")

    m = model_factory().fit(labeled, list(range(len(labeled))))

    raw, lengths, ids = [], [], []
    for r in test_rows:
        X, _, zc = build_doc_features(r, ent_te, kgw_te, uni_te)
        doc = dict(X=X, zc=zc, n=len(X))
        raw.append(m.predict(doc))
        lengths.append(len(X))
        ids.append(r["document_id"])

    pooled = np.concatenate(raw)
    unit = rank_to_unit(pooled)
    out_path = out_path or HERE / "submission_token_stack.jsonl"
    off = 0
    with open(out_path, "w", encoding="utf-8") as fh:
        for did, L in zip(ids, lengths):
            sc = np.clip(unit[off:off + L], 0.0, 1.0).tolist()
            off += L
            fh.write(json.dumps({"document_id": did, "scores": sc}, separators=(",", ":")))
            fh.write("\n")
    print(f"wrote {out_path} ({len(ids)} docs, {off} tokens)")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--cv-only", action="store_true")
    args = ap.parse_args()

    if not HAVE_SK:
        raise SystemExit("sklearn required")

    t0 = time.time()
    print("Loading train+val features (0.5B entropy, H=22)...")
    train = load_split("train")
    val = load_split("validation")
    docs = train + val
    print(f"  {len(docs)} docs, {sum(d['n'] for d in docs)} tokens in {time.time()-t0:.1f}s\n")

    # baselines on pooled labeled
    y_all = np.concatenate([d["y"] for d in docs])
    zc_all = np.concatenate([d["zc"] for d in docs])
    base_zc = metric.tpr_at_fpr(zc_all, y_all, TARGET_FPR)
    print(f"baseline zc (entropy H=22): pooled TPR@0.1%FPR = {base_zc:.4f}")

    # load entropy jsonl baseline if present
    ent_raw = _load_raw_jsonl("textseal_gumbel_entropy", "validation")
    ent_raw_tr = _load_raw_jsonl("textseal_gumbel_entropy", "train")
    if ent_raw:
        er = []
        for d in docs:
            did = d["document_id"]
            m = ent_raw_tr if did in ent_raw_tr else ent_raw
            # fallback: use zc
            er.append(d["zc"])
        # skip - use zc from our recompute

    models = [
        ("oracle_zc", OracleZC),
        ("logreg_stack", LogRegStacker),
        ("histGB_stack", HistStacker),
        ("histGB_deep", lambda: HistStacker(max_depth=6, min_samples_leaf=50)),
    ]

    print("\n=== grouped 5-fold CV (document-level) ===")
    best_name, best_tpr = "oracle_zc", 0.0
    for name, fac in models:
        mu, sd = grouped_cv(fac, docs, k=5, seeds=(0, 1, 2))
        flag = " *" if mu > base_zc else ""
        if mu > best_tpr:
            best_tpr, best_name = mu, name
        print(f"  {name:20s} CV={mu:.4f} ± {sd:.4f}  (Δ vs zc {mu-base_zc:+.4f}){flag}")

    print(f"\ninsample (optimistic ceiling check):")
    for name, fac in models:
        t = eval_insample(docs, fac)
        print(f"  {name:20s} insample={t:.4f}")

    print(f"\nbest CV: {best_name} = {best_tpr:.4f} (zc baseline {base_zc:.4f})")

    if args.submit or (best_tpr > base_zc + 0.005 and not args.cv_only):
        fac = dict(models)[best_name]
        build_submission(fac)
    elif args.submit:
        build_submission(HistStacker)


if __name__ == "__main__":
    main()
