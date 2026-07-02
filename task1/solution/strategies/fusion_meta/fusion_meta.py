"""Supervised meta-model fusion of the per-family watermark detectors (task1).

Goal: fuse the per-token signals from `textseal_gumbel`, `kgw`, `unigram` into
one per-token watermark probability that beats the current best single family
(`textseal_gumbel` alone, validation TPR@0.1%FPR = 0.2336) on the official
metric (TPR @ 0.1% FPR, pooled over all tokens).

Honest evaluation: only `validation` (90 docs) has BOTH labels and family
signals, so every learned variant is scored by GROUPED K-FOLD CV over
documents -- fit on k-1 folds' pooled tokens, predict the held-out fold, pool
all held-out predictions, compute ONE pooled TPR@0.1%FPR. That is the number we
report (never in-sample). For the real submission we refit on ALL validation
docs and apply to `scores_test.jsonl`.

Key empirical facts that drive the design (see REPORT.md):
  * `textseal_gumbel` raw = max(gumbel_z, textseal_z) is the dominant signal but
    is ~0 (blind) on ~47% of positives (the KGW/Unigram-family tokens).
  * `kgw` raw (green z) is *cleanly* calibrated at its top: raw>~4 is ~99-100%
    positive, so it can RESCUE tg-silent positives -- but it can only rank a
    small fraction of positives, hence its low standalone score.
  * `unigram` raw is near-noise (its greenlist RNG never matched) -> the model
    should down-weight it; it does.
  * Fusions that *replace* tg's ranking (max/mean over calibrated scores) do NOT
    help because tg's own ranking already yields 0.2336. The lift comes only
    from ADDING kgw's high-confidence tail on top of tg's ranking.

Run:
  python fusion_meta.py --cv          # honest grouped-CV table for all variants
  python fusion_meta.py --submit      # refit best on all val -> submission_meta.jsonl
  python fusion_meta.py               # --cv, then build submission iff best > baseline

GPU-free: numpy + sklearn only. Never touches torch / models / the GPU.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Paths / imports from the shared harness.
# ---------------------------------------------------------------------------
MY_DIR = Path(__file__).resolve().parent                     # .../strategies/fusion_meta
STRAT_DIR = MY_DIR.parent                                    # .../strategies
SOLUTION_DIR = STRAT_DIR.parent                              # .../task1/solution
sys.path.insert(0, str(SOLUTION_DIR))
from common import data, metric  # noqa: E402

TARGET_FPR = 0.001
BASELINE_TPR = 0.2336            # textseal_gumbel alone, validation (the bar to beat)
FAMILIES = ["textseal_gumbel", "kgw", "unigram"]
# bundle-key names for the three family raw channels (tg = combined max(zg,zt))
FAM_COLS = ["tg", "kgw", "unigram"]
ENTROPY_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

# Optional deps -------------------------------------------------------------
try:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.isotonic import IsotonicRegression
    HAVE_SKLEARN = True
except Exception:  # pragma: no cover - sklearn is expected to be present
    HAVE_SKLEARN = False


# ---------------------------------------------------------------------------
# Data loading -> a list of per-document feature bundles.
# ---------------------------------------------------------------------------
def _load_family_raw(split: str) -> dict[str, dict[str, np.ndarray]]:
    """Return {family: {document_id: raw np.array}} from scores_<split>.jsonl."""
    out: dict[str, dict[str, np.ndarray]] = {}
    for fam in FAMILIES:
        f = STRAT_DIR / fam / f"scores_{split}.jsonl"
        rows: dict[str, np.ndarray] = {}
        if f.is_file():
            with open(f, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    r = json.loads(line)
                    rows[r["document_id"]] = np.asarray(r["raw"], dtype=float)
        out[fam] = rows
    return out


def _channel_zs(token_ids):
    """(gumbel_z, textseal_z) via the textseal_gumbel detector (GPU-free).

    Falls back to (None, None) if the module can't be imported; callers then use
    the combined `raw` from the jsonl instead.
    """
    try:
        sys.path.insert(0, str(STRAT_DIR / "textseal_gumbel"))
        import wm_detect  # noqa: E402
        zg, zt = wm_detect.channel_zs(token_ids)
        return np.asarray(zg, float), np.asarray(zt, float)
    except Exception:
        return None, None


def _maybe_load_entropy(split: str):
    """Load the cached per-token entropy signal if the GPU job has produced it.

    Returns (dict doc_id->array, True) if present, else ({}, False). This is the
    single clean hook for the extra per-token feature; we never block on it.
    """
    try:
        from common import entropy  # noqa: E402
        ent = entropy.load_entropy(split, ENTROPY_MODEL)
        return ent, True
    except Exception:
        return {}, False


def load_docs(split: str):
    """Build the per-document bundles used by every model + CV.

    Each bundle: document_id, n, token_ids, labels (if present), and the aligned
    per-token feature arrays: tg (combined max), zg, zt, kgw, unigram, relpos,
    and entropy (if cached). Lengths are enforced == len(token_ids).
    """
    rows = data.load(split)
    fam_raw = _load_family_raw(split)
    ent, ent_ok = _maybe_load_entropy(split)
    docs = []
    for r in rows:
        did = r["document_id"]
        n = len(r["token_ids"])
        tg = fam_raw["textseal_gumbel"].get(did)
        if tg is None or len(tg) != n:
            tg = np.zeros(n)
        zg, zt = _channel_zs(r["token_ids"])
        if zg is None or len(zg) != n:
            zg, zt = tg.copy(), tg.copy()          # fallback: both == combined
        kg = fam_raw["kgw"].get(did)
        if kg is None or len(kg) != n:
            kg = np.zeros(n)
        ug = fam_raw["unigram"].get(did)
        if ug is None or len(ug) != n:
            ug = np.zeros(n)
        relpos = (np.arange(n) / max(n - 1, 1)) if n > 1 else np.zeros(n)
        ev = ent.get(did) if ent_ok else None
        if ev is None or len(ev) != n:
            ev = None
        bundle = dict(document_id=did, n=n, token_ids=r["token_ids"],
                      labels=(np.asarray(r["labels"], int) if "labels" in r else None),
                      tg=tg, zg=zg, zt=zt, kgw=kg, unigram=ug, relpos=relpos,
                      entropy=(None if ev is None else np.asarray(ev, float)))
        docs.append(bundle)
    return docs, ent_ok


# ---------------------------------------------------------------------------
# Feature matrix builder (centralized so models stay tiny + comparable).
# ---------------------------------------------------------------------------
def build_X(bundle, cols):
    """Stack the named per-token feature arrays into (n_tokens, n_cols)."""
    return np.column_stack([bundle[c] for c in cols])


def pooled_X(docs, idx, cols):
    return np.concatenate([build_X(docs[i], cols) for i in idx], axis=0)


def pooled_y(docs, idx):
    return np.concatenate([docs[i]["labels"] for i in idx], axis=0)


def tpr(scores, labels) -> float:
    return metric.tpr_at_fpr(scores, labels, TARGET_FPR)


# ---------------------------------------------------------------------------
# Models. Each exposes .fit(docs, train_idx) and .predict(bundle)->np.ndarray.
# A tiny tg-raw tiebreak (1e-6 * tg) is added to break probability plateaus so
# the rank-based metric keeps tg's within-plateau ordering; it never changes the
# coarse ranking.
# ---------------------------------------------------------------------------
TIEBREAK = 1e-6


class BaselineTG:
    """Control: the current best = textseal_gumbel raw alone (no fitting)."""
    name = "baseline: textseal_gumbel raw"

    def fit(self, docs, tr):
        return self

    def predict(self, b):
        return b["tg"].copy()


class NumpyLogReg:
    """Standardized logistic regression in pure numpy (sklearn-free fallback)."""
    def __init__(self, cols, epochs=600, lr=0.5, l2=1e-4, class_weight=False):
        self.cols, self.epochs, self.lr, self.l2 = cols, epochs, lr, l2
        self.class_weight = class_weight
        self.name = f"numpy-logreg({'+'.join(cols)})"

    def fit(self, docs, tr):
        X = pooled_X(docs, tr, self.cols)
        y = pooled_y(docs, tr).astype(float)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Xs = np.c_[(X - self.mu) / self.sd, np.ones(len(X))]
        w = np.zeros(Xs.shape[1])
        sw = np.ones(len(y))
        if self.class_weight:
            p1 = y.mean()
            sw = np.where(y == 1, 0.5 / max(p1, 1e-9), 0.5 / max(1 - p1, 1e-9))
        for _ in range(self.epochs):
            p = 1 / (1 + np.exp(-(Xs @ w)))
            g = Xs.T @ ((p - y) * sw) / len(y) + self.l2 * w
            w -= self.lr * g
        self.w = w
        return self

    def predict(self, b):
        X = build_X(b, self.cols)
        Xs = np.c_[(X - self.mu) / self.sd, np.ones(len(X))]
        return 1 / (1 + np.exp(-(Xs @ self.w)))

    def coefficients(self):
        return dict(zip(self.cols, self.w[:-1]))


class SklearnLogReg:
    """sklearn LogisticRegression on standardized raw features (optionally
    isotonic-calibrated per feature first, and/or class-balanced)."""
    def __init__(self, cols, calibrate=False, class_weight=None):
        self.cols, self.calibrate, self.class_weight = cols, calibrate, class_weight
        tag = "iso+" if calibrate else ""
        bw = ",balanced" if class_weight == "balanced" else ""
        self.name = f"sklearn-logreg({tag}{'+'.join(cols)}{bw})"

    def _cal(self, X, fit):
        if not self.calibrate:
            return X
        if fit:
            self.iso = []
            for j in range(X.shape[1]):
                ir = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
                ir.fit(X[:, j], self._y)
                self.iso.append(ir)
        return np.column_stack([self.iso[j].predict(X[:, j]) for j in range(X.shape[1])])

    def fit(self, docs, tr):
        X = pooled_X(docs, tr, self.cols)
        y = pooled_y(docs, tr)
        self._y = y
        Xc = self._cal(X, fit=True)
        self.mu, self.sd = Xc.mean(0), Xc.std(0) + 1e-9
        self.clf = LogisticRegression(C=1.0, max_iter=2000,
                                      class_weight=self.class_weight)
        self.clf.fit((Xc - self.mu) / self.sd, y)
        return self

    def predict(self, b):
        X = build_X(b, self.cols)
        Xc = self._cal(X, fit=False)
        p = self.clf.predict_proba((Xc - self.mu) / self.sd)[:, 1]
        return p + TIEBREAK * b["tg"]

    def coefficients(self):
        return dict(zip(self.cols, self.clf.coef_[0]))


class IsoSoftOR:
    """Per-family monotone (isotonic) calibration -> learned weighted soft-OR.

    p_f = P(label=1 | raw_f) via isotonic; combined = 1 - prod_f (1 - w_f p_f).
    The per-family weights w_f are selected on the training pool by a small grid
    (this is the "learned weighting"); a tiny within-family rank tiebreak keeps
    ranking inside isotonic plateaus.
    """
    name = "iso soft-OR (weighted)"
    W_GRID = [0.0, 0.25, 0.5, 1.0]

    def __init__(self, cols=None):
        self.cols = cols if cols is not None else list(FAM_COLS)

    @staticmethod
    def _rankn(s):
        return np.argsort(np.argsort(s)) / max(len(s), 1)

    def fit(self, docs, tr):
        self.iso = {}
        for f in self.cols:
            X = np.concatenate([docs[i][f] for i in tr])
            y = pooled_y(docs, tr)
            ir = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            ir.fit(X, y)
            self.iso[f] = ir
        # weights: tg fixed at 1.0 (dominant); grid-search kgw & unigram weights.
        y = pooled_y(docs, tr)
        cal = {f: np.clip(self.iso[f].predict(np.concatenate([docs[i][f] for i in tr])), 0, 1)
               + TIEBREAK * self._rankn(np.concatenate([docs[i][f] for i in tr]))
               for f in self.cols}
        best = (-1.0, {f: 1.0 for f in self.cols})
        for wk in self.W_GRID:
            for wu in self.W_GRID:
                w = {"tg": 1.0, "kgw": wk, "unigram": wu}
                comb = 1.0 - np.prod([1.0 - np.clip(w[f] * cal[f], 0, 1) for f in self.cols], axis=0)
                t = tpr(comb, y)
                if t > best[0]:
                    best = (t, dict(w))
        self.w = best[1]
        return self

    def predict(self, b):
        cal = {f: np.clip(self.iso[f].predict(b[f]), 0, 1) + TIEBREAK * self._rankn(b[f])
               for f in self.cols}
        comb = 1.0 - np.prod([1.0 - np.clip(self.w[f] * cal[f], 0, 1) for f in self.cols], axis=0)
        return comb

    def importance(self):
        return dict(self.w)


class AdditiveBoost:
    """tg raw + sum_f lam_f * relu(z_f - c_f): keep tg's ranking, sparsely add a
    family's high-confidence tail. (c_f, lam_f) selected per fit on the training
    pool by grid maximizing train TPR@0.1%FPR. Uses kgw (+ optionally unigram)."""
    C_GRID = [3.0, 3.5, 4.0]
    LAM_GRID = [2.0, 4.0, 8.0, 16.0]

    def __init__(self, boosters=("kgw",)):
        self.boosters = boosters
        self.name = f"additive-boost(tg+{'+'.join(boosters)})"

    def fit(self, docs, tr):
        tgp = np.concatenate([docs[i]["tg"] for i in tr])
        y = pooled_y(docs, tr)
        fp = {f: np.concatenate([docs[i][f] for i in tr]) for f in self.boosters}
        self.params = {}
        base = tgp.copy()
        # greedily fit each booster's (c, lam) on top of tg + already-fit boosters
        for f in self.boosters:
            best = (-1.0, (self.C_GRID[len(self.C_GRID) // 2], 0.0))
            for c in self.C_GRID:
                for lam in self.LAM_GRID:
                    comb = base + lam * np.maximum(0.0, fp[f] - c)
                    t = tpr(comb, y)
                    if t > best[0]:
                        best = (t, (c, lam))
            self.params[f] = best[1]
            c, lam = best[1]
            base = base + lam * np.maximum(0.0, fp[f] - c)
        return self

    def predict(self, b):
        comb = b["tg"].copy()
        for f in self.boosters:
            c, lam = self.params[f]
            comb = comb + lam * np.maximum(0.0, b[f] - c)
        return comb

    def importance(self):
        return {f: {"c": c, "lam": lam} for f, (c, lam) in self.params.items()}


class HistGB:
    """Monotone histogram gradient boosting on the family raw channels.

    Best CV config found: combined tg + kgw + unigram (splitting tg into its two
    channels or adding positional features OVERFITS the 90 docs and hurts). All
    monotone-increasing; class-balanced; small trees + L2 to regularize. Output
    probability is tie-broken by tg raw so the metric keeps tg's fine ordering.
    """
    def __init__(self, cols=("tg", "kgw", "unigram"), monotone=None,
                 max_iter=200, max_depth=3, learning_rate=0.05,
                 l2=1.0, min_samples_leaf=200, class_weight="balanced",
                 tiebreak=True):
        self.cols = list(cols)
        self.monotone = monotone if monotone is not None else [1] * len(self.cols)
        self.kw = dict(max_iter=max_iter, max_depth=max_depth,
                       learning_rate=learning_rate, l2_regularization=l2,
                       min_samples_leaf=min_samples_leaf,
                       class_weight=class_weight, random_state=0)
        self.tiebreak = tiebreak
        self.name = f"histGB({'+'.join(self.cols)})"

    def fit(self, docs, tr):
        X = pooled_X(docs, tr, self.cols)
        y = pooled_y(docs, tr)
        self.clf = HistGradientBoostingClassifier(monotonic_cst=self.monotone, **self.kw)
        self.clf.fit(X, y)
        return self

    def predict(self, b):
        p = self.clf.predict_proba(build_X(b, self.cols))[:, 1]
        return p + (TIEBREAK * b["tg"] if self.tiebreak else 0.0)


class RankEnsemble:
    """Average the within-pool ranks of two sub-models (variance reduction)."""
    def __init__(self, make_a, make_b, name):
        self.make_a, self.make_b, self.name = make_a, make_b, name

    def fit(self, docs, tr):
        self.a = self.make_a().fit(docs, tr)
        self.b = self.make_b().fit(docs, tr)
        return self

    def predict(self, b):
        # Rank-averaging must happen over the whole pooled held-out set, not
        # per doc, so we emit a marker with both sub-model score streams and let
        # `_finalize` do the pooled rank-average (see grouped_cv).
        return ("ENSEMBLE", self.a.predict(b), self.b.predict(b))


# ---------------------------------------------------------------------------
# Grouped K-fold CV over documents -> one honest pooled TPR@0.1%FPR per seed.
# ---------------------------------------------------------------------------
def grouped_cv(make_model, docs, seeds=(0, 1, 2, 3, 4), k=5):
    """Fit on k-1 folds, predict held-out, pool ALL held-out preds -> TPR. Repeat
    over seeds (different doc->fold shuffles) and return (mean, std, per-seed)."""
    n = len(docs)
    per_seed = []
    for seed in seeds:
        perm = np.random.RandomState(seed).permutation(n)
        folds = np.array_split(perm, k)
        pooled_s, pooled_y_ = [], []
        for te in folds:
            te = list(te)
            tr = [i for i in range(n) if i not in te]
            model = make_model().fit(docs, tr)
            for i in te:
                pred = model.predict(docs[i])
                pooled_s.append(pred)
                pooled_y_.append(docs[i]["labels"])
        s = _finalize(pooled_s)
        y = np.concatenate(pooled_y_)
        per_seed.append(tpr(s, y))
    per_seed = np.array(per_seed)
    return float(per_seed.mean()), float(per_seed.std()), per_seed.tolist()


def _finalize(pooled_s):
    """Concatenate a pool of per-doc prediction arrays, resolving the ensemble
    marker (rank-average of two sub-model score streams over the whole pool)."""
    if pooled_s and isinstance(pooled_s[0], tuple) and pooled_s[0][0] == "ENSEMBLE":
        a = np.concatenate([p[1] for p in pooled_s])
        b = np.concatenate([p[2] for p in pooled_s])
        ra = np.argsort(np.argsort(a)) / max(len(a), 1)
        rb = np.argsort(np.argsort(b)) / max(len(b), 1)
        return 0.5 * ra + 0.5 * rb
    return np.concatenate(pooled_s)


# ---------------------------------------------------------------------------
# Variant registry + per-family importance analyses.
# ---------------------------------------------------------------------------
def variant_factories(ent_ok=False):
    """Ordered list of (label, make_model) for the CV table. Entropy-augmented
    variants are included only when the entropy cache is present."""
    v = []
    v.append(("baseline_tg", lambda: BaselineTG()))
    if HAVE_SKLEARN:
        v.append(("logreg_raw", lambda: SklearnLogReg(FAM_COLS)))
        v.append(("logreg_raw_balanced", lambda: SklearnLogReg(FAM_COLS, class_weight="balanced")))
        v.append(("logreg_iso_calib", lambda: SklearnLogReg(FAM_COLS, calibrate=True)))
    v.append(("numpy_logreg", lambda: NumpyLogReg(FAM_COLS)))
    if HAVE_SKLEARN:
        v.append(("iso_softOR_weighted", lambda: IsoSoftOR()))
    v.append(("additive_boost_kgw", lambda: AdditiveBoost(("kgw",))))
    v.append(("additive_boost_kgw_uni", lambda: AdditiveBoost(("kgw", "unigram"))))
    if HAVE_SKLEARN:
        v.append(("histGB", lambda: HistGB()))
        v.append(("ensemble_histGB+boost",
                  lambda: RankEnsemble(lambda: HistGB(), lambda: AdditiveBoost(("kgw",)),
                                       "ensemble(histGB, additive-boost)")))
        if ent_ok:
            v.append(("histGB_entropy",
                      lambda: HistGB(cols=("tg", "kgw", "unigram", "entropy"),
                                     monotone=[1, 1, 1, 0])))
    return v


def drop_one_importance(docs, seeds=(0, 1, 2, 3, 4)):
    """Feature-family importance for the chosen model (HistGB) via drop-one-family
    grouped-CV: how much CV TPR falls when a family is removed."""
    if not HAVE_SKLEARN:
        return {}
    subsets = {
        "tg+kgw+unigram (full)": ["tg", "kgw", "unigram"],
        "tg+kgw (drop unigram)": ["tg", "kgw"],
        "tg+unigram (drop kgw)": ["tg", "unigram"],
        "tg only": ["tg"],
    }
    out = {}
    for label, cols in subsets.items():
        mono = [1] * len(cols)
        mu, sd, _ = grouped_cv(lambda c=cols, m=mono: HistGB(cols=c, monotone=m), docs, seeds)
        out[label] = (mu, sd)
    return out


def permutation_importance_tpr(docs, cols=("tg", "kgw", "unigram"), n_repeat=5):
    """Token-level permutation importance under the TPR@0.1%FPR metric: refit
    HistGB on ALL val, then shuffle each feature column in the pooled val matrix
    and measure the drop in (in-sample) TPR. Interpretable per-family weight."""
    if not HAVE_SKLEARN:
        return {}
    idx = list(range(len(docs)))
    model = HistGB(cols=cols).fit(docs, idx)
    X = pooled_X(docs, idx, list(cols))
    y = pooled_y(docs, idx)
    tg = np.concatenate([d["tg"] for d in docs])
    base = tpr(model.clf.predict_proba(X)[:, 1] + TIEBREAK * tg, y)
    rng = np.random.RandomState(0)
    imp = {}
    for j, c in enumerate(cols):
        drops = []
        for _ in range(n_repeat):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            drops.append(base - tpr(model.clf.predict_proba(Xp)[:, 1] + TIEBREAK * tg, y))
        imp[c] = (float(np.mean(drops)), float(np.std(drops)))
    return base, imp


# ---------------------------------------------------------------------------
# Submission builder (refit on ALL val -> score test -> validated jsonl).
# ---------------------------------------------------------------------------
def _validate_and_write(out_path, rows_scores):
    """rows_scores: list of (document_id, np.ndarray). Enforce the hard contract
    (one row/doc, finite, [0,1], exact length is checked by caller) then write."""
    out_path = Path(out_path)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    n_tokens = 0
    with open(tmp, "w", encoding="utf-8") as fh:
        for did, sc in rows_scores:
            sc = np.asarray(sc, float)
            if not np.all(np.isfinite(sc)) or sc.min() < 0.0 or sc.max() > 1.0:
                raise ValueError(f"{did}: scores outside [0,1] or non-finite")
            fh.write(json.dumps({"document_id": did, "scores": sc.tolist()},
                                separators=(",", ":")))
            fh.write("\n")
            n_tokens += len(sc)
    tmp.replace(out_path)
    return n_tokens


def _to_unit(scores):
    """Map arbitrary real scores to [0,1] by rank (monotone -> metric-preserving).
    The metric is rank-based so the exact map is irrelevant; rank keeps full
    resolution and guarantees the [0,1] contract."""
    r = np.argsort(np.argsort(scores)).astype(float)
    return r / max(len(r) - 1, 1)


def build_submission(make_model, out_name="submission_meta.jsonl"):
    """Refit `make_model` on ALL validation docs, score every test doc, and write
    a validated submission (exact per-doc length, finite, [0,1])."""
    val_docs, _ = load_docs("validation")
    test_docs, ent_ok = load_docs("test")
    model = make_model().fit(val_docs, list(range(len(val_docs))))
    # score test per doc, then rank->[0,1] over the POOLED test tokens (matches
    # how the metric pools) while preserving exact per-doc lengths.
    raw_scores, lengths, ids = [], [], []
    for b in test_docs:
        pred = model.predict(b)
        if isinstance(pred, tuple) and pred[0] == "ENSEMBLE":
            raise RuntimeError("ensemble is not directly submittable; "
                               "use --model histGB / histGB_entropy / additive_boost_kgw")
        raw_scores.append(np.asarray(pred, float))
        lengths.append(len(pred))
        ids.append(b["document_id"])
    pooled = np.concatenate(raw_scores)
    unit = _to_unit(pooled)
    rows_scores, off = [], 0
    for did, L, b in zip(ids, lengths, test_docs):
        assert L == b["n"], f"{did}: length {L} != {b['n']}"
        rows_scores.append((did, unit[off:off + L]))
        off += L
    out_path = MY_DIR / out_name
    n_tokens = _validate_and_write(out_path, rows_scores)
    print(f"wrote {out_path}  ({len(rows_scores)} docs, {n_tokens} scores, "
          f"entropy_feature={'yes' if ent_ok else 'no'})")
    return out_path


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------
def run_cv(seeds=(0, 1, 2, 3, 4), k=5):
    docs, ent_ok = load_docs("validation")
    print(f"loaded {len(docs)} validation docs; entropy feature available: {ent_ok}")
    print(f"baseline (textseal_gumbel raw) = {BASELINE_TPR:.4f}\n")
    print(f"{'variant':32s} {'CV TPR@0.1%FPR':>16s} {'std':>8s}  {'Δvs base':>9s}")
    print("-" * 72)
    results = {}
    for label, make in variant_factories(ent_ok):
        t0 = time.time()
        mu, sd, per = grouped_cv(make, docs, seeds, k)
        results[label] = dict(mean=mu, std=sd, per_seed=per, secs=time.time() - t0)
        flag = " *" if mu > BASELINE_TPR + 1e-9 else ""
        print(f"{label:32s} {mu:16.4f} {sd:8.4f}  {mu - BASELINE_TPR:+9.4f}{flag}")
    # importance
    print("\ndrop-one-family importance (HistGB, grouped-CV TPR@0.1%FPR):")
    for label, (mu, sd) in drop_one_importance(docs, seeds).items():
        print(f"  {label:28s} {mu:.4f} ± {sd:.4f}")
    pi = permutation_importance_tpr(docs)
    if pi:
        base, imp = pi
        print(f"\npermutation importance (HistGB, in-sample base TPR={base:.4f}, "
              f"drop when feature shuffled):")
        for c, (m, s) in imp.items():
            print(f"  {c:16s} Δ={m:+.4f} ± {s:.4f}")
    # save machine-readable results
    with open(MY_DIR / "cv_results.json", "w") as fh:
        json.dump(dict(baseline=BASELINE_TPR, entropy_available=ent_ok,
                       seeds=list(seeds), k=k, results=results), fh, indent=2)
    best = max(results.items(), key=lambda kv: kv[1]["mean"])
    print(f"\nbest variant: {best[0]}  CV={best[1]['mean']:.4f} "
          f"(baseline {BASELINE_TPR:.4f}; beats baseline: "
          f"{best[1]['mean'] > BASELINE_TPR})")
    return results, best


# name -> factory for the submission (base models only; not the ensemble marker)
SUBMIT_FACTORIES = {
    "histGB": lambda: HistGB(),
    "histGB_entropy": lambda: HistGB(cols=("tg", "kgw", "unigram", "entropy"),
                                     monotone=[1, 1, 1, 0]),
    "additive_boost_kgw": lambda: AdditiveBoost(("kgw",)),
    "baseline_tg": lambda: BaselineTG(),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", action="store_true", help="run grouped-CV comparison table")
    ap.add_argument("--submit", action="store_true", help="build submission_meta.jsonl")
    ap.add_argument("--model", default="histGB", choices=list(SUBMIT_FACTORIES),
                    help="model to submit with (default: histGB, best CV)")
    ap.add_argument("--seeds", type=int, default=5, help="number of CV seeds")
    args = ap.parse_args()
    seeds = tuple(range(args.seeds))

    if args.submit and not args.cv:
        build_submission(SUBMIT_FACTORIES[args.model])
        return
    # default or --cv: always run CV
    results, best = run_cv(seeds)
    if args.submit or (not args.cv):
        # build submission from the best beating variant that is submittable
        if best[1]["mean"] > BASELINE_TPR and best[0] in SUBMIT_FACTORIES:
            build_submission(SUBMIT_FACTORIES[best[0]])
        elif best[1]["mean"] > BASELINE_TPR:
            # best is the ensemble (not directly submittable) -> use histGB
            print(f"best ({best[0]}) not directly submittable; using histGB instead")
            build_submission(SUBMIT_FACTORIES["histGB"])
        else:
            print("no variant beats baseline on CV -> no submission written")


if __name__ == "__main__":
    main()
