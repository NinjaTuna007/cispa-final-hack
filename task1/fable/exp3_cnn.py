"""Experiment 3: dilated 1D CNN (TCN) over per-token features within each doc.

Per-token watermark localization. Input: per-token feature vectors (standardized
with train-fold statistics), output: per-token logit. Trained per grouped-CV fold
with an internal validation split of the fold's train docs for early stopping.

Metric: pooled TPR@0.1%FPR over all tokens, via repeated grouped-document OOF.
Baseline: zmax_w22 single feature (~0.2249).

Variants tried:
  - full : all 45 features, dilations 1,2,4,8  (RF ~ 60 tokens)
  - wide : all 45 features, dilations 1,2,4,8,16 (RF ~ 125 tokens)
  - raw  : raw per-token channels only (no precomputed windowed-z), dil 1..16
Then blends of the best CNN OOF with zmax_w22 (rank-average + logistic).

Re-runnable: fit_full(...) trains an ensemble on all trainval; predict_test(...)
scores the test split (test inference NOT run here).
"""
from __future__ import annotations
import sys, time, os
import numpy as np
import torch
import torch.nn as nn
from lab import load_trainval, load, repeated_oof, tpr_at_fpr, fmt, doc_slices

torch.manual_seed(0)
np.random.seed(0)

FPRS = (0.001, 0.0005, 0.002)

# ---- device: MPS is ~10x faster here than CPU for these padded conv batches --
_DEV = os.environ.get("EXP3_DEVICE",
                      "mps" if torch.backends.mps.is_available() else "cpu")
if _DEV == "mps" and not torch.backends.mps.is_available():
    _DEV = "cpu"
DEVICE = torch.device(_DEV)

# raw per-token channels only (let the CNN learn its own windowing)
RAW_COLS = ["raw_gumbel", "raw_textseal", "green_kgw", "green_uni",
            "H", "sqrtH", "H7", "sqrtH7", "logp", "rank_log", "ptop1",
            "relpos", "logn", "dist_edge"]


# --------------------------------------------------------------------------- #
#  Model: residual dilated temporal conv net (TCN)
# --------------------------------------------------------------------------- #
class TCNBlock(nn.Module):
    def __init__(self, ch, dilation, kernel=3, dropout=0.15):
        super().__init__()
        pad = dilation * (kernel - 1) // 2
        self.conv1 = nn.Conv1d(ch, ch, kernel, padding=pad, dilation=dilation)
        self.conv2 = nn.Conv1d(ch, ch, 1)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.norm = nn.GroupNorm(1, ch)  # layernorm-ish over channels, len-agnostic

    def forward(self, x):
        h = self.conv1(x)
        h = self.act(h)
        h = self.drop(h)
        h = self.conv2(h)
        return self.act(self.norm(x + h))


class TCN(nn.Module):
    def __init__(self, n_feat, ch=48, dilations=(1, 2, 4, 8), dropout=0.15):
        super().__init__()
        self.inp = nn.Conv1d(n_feat, ch, 1)
        self.blocks = nn.ModuleList(
            [TCNBlock(ch, d, dropout=dropout) for d in dilations])
        self.head = nn.Sequential(nn.Conv1d(ch, ch, 1), nn.GELU(),
                                  nn.Conv1d(ch, 1, 1))

    def forward(self, x):            # x: [B, F, L]
        h = self.inp(x)
        for b in self.blocks:
            h = b(h)
        return self.head(h).squeeze(1)   # [B, L]


# --------------------------------------------------------------------------- #
#  Data helpers
# --------------------------------------------------------------------------- #
def docs_in(idx, slices):
    """Return the (lo,hi) doc slices whose tokens are contained in idx (sorted).

    Fold assignment is per-doc, so a doc is entirely in idx or entirely out."""
    s = np.zeros(1, bool)  # placeholder
    idxset = np.zeros(slices[-1][1], bool)
    idxset[idx] = True
    return [(lo, hi) for lo, hi in slices if idxset[lo]]


def pad_batch(seqs, labs, device):
    """seqs: list [Li,F], labs: list [Li] -> Xpad[B,F,Lmax], Ypad, mask."""
    B = len(seqs)
    F = seqs[0].shape[1]
    L = max(s.shape[0] for s in seqs)
    Xp = np.zeros((B, F, L), np.float32)
    Yp = np.zeros((B, L), np.float32)
    M = np.zeros((B, L), np.float32)
    for i, (s, y) in enumerate(zip(seqs, labs)):
        n = s.shape[0]
        Xp[i, :, :n] = s.T
        Yp[i, :n] = y
        M[i, :n] = 1.0
    return (torch.from_numpy(Xp).to(device),
            torch.from_numpy(Yp).to(device),
            torch.from_numpy(M).to(device))


# --------------------------------------------------------------------------- #
#  Train one model on a set of docs, early-stop on internal val docs
# --------------------------------------------------------------------------- #
def train_model(train_docs, val_docs, Xs, y, n_feat, cfg, seed):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = TCN(n_feat, ch=cfg["ch"], dilations=cfg["dil"],
                dropout=cfg["dropout"]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"],
                           weight_decay=cfg["wd"])
    bce = nn.BCEWithLogitsLoss(reduction="none")

    tr_seqs = [Xs[lo:hi] for lo, hi in train_docs]
    tr_labs = [y[lo:hi].astype(np.float32) for lo, hi in train_docs]

    # precompute val padded batch + labels for metric
    if val_docs:
        vseqs = [Xs[lo:hi] for lo, hi in val_docs]
        vlabs = [y[lo:hi].astype(np.float32) for lo, hi in val_docs]
        Vx, _, Vm = pad_batch(vseqs, vlabs, DEVICE)
        vy_flat = np.concatenate(vlabs)

    bs = cfg["bs"]
    best_metric = -1.0
    best_state = None
    patience = cfg["patience"]
    bad = 0
    order = np.arange(len(tr_seqs))
    for ep in range(cfg["max_ep"]):
        model.train()
        perm = torch.randperm(len(tr_seqs), generator=g).numpy()
        for i in range(0, len(perm), bs):
            bidx = perm[i:i + bs]
            Xb, Yb, Mb = pad_batch([tr_seqs[j] for j in bidx],
                                    [tr_labs[j] for j in bidx], DEVICE)
            opt.zero_grad()
            logit = model(Xb)
            loss = (bce(logit, Yb) * Mb).sum() / Mb.sum()
            loss.backward()
            opt.step()

        if not val_docs:
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            continue
        # early stop on val pooled TPR@0.1%
        model.eval()
        with torch.no_grad():
            vlogit = model(Vx).cpu().numpy()
        vscore = np.concatenate([vlogit[i, :hi - lo]
                                 for i, (lo, hi) in enumerate(val_docs)])
        m = tpr_at_fpr(vscore, vy_flat, 0.001)
        if m > best_metric + 1e-5:
            best_metric = m
            best_state = {k: v.detach().clone()
                          for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def predict_docs(model, docs, Xs):
    with torch.no_grad():
        seqs = [Xs[lo:hi] for lo, hi in docs]
        Xp, _, _ = pad_batch(seqs, [np.zeros(s.shape[0], np.float32) for s in seqs],
                             DEVICE)
        logit = model(Xp).cpu().numpy()
    return np.concatenate([logit[i, :hi - lo]
                           for i, (lo, hi) in enumerate(docs)])


# --------------------------------------------------------------------------- #
#  fit_predict factory for repeated_oof (with internal val + seed ensembling)
# --------------------------------------------------------------------------- #
def make_fp(X, y, groups, cols, cfg, n_seeds=2, val_frac=0.18):
    slices = doc_slices(groups)
    ci = cols  # column indices
    n_feat = len(ci)

    def fit_predict(trn, te):
        # standardize on train-fold tokens
        mu = X[trn][:, ci].mean(0)
        sd = X[trn][:, ci].std(0) + 1e-6
        Xs = ((X[:, ci] - mu) / sd).astype(np.float32)

        tr_docs = docs_in(trn, slices)
        te_docs = docs_in(te, slices)
        rng = np.random.default_rng(cfg.get("seed0", 0) + len(trn))
        perm = rng.permutation(len(tr_docs))
        nval = max(4, int(round(val_frac * len(tr_docs))))
        val_docs = [tr_docs[i] for i in perm[:nval]]
        fit_docs = [tr_docs[i] for i in perm[nval:]]

        preds = np.zeros(len(te), np.float64)
        # te is sorted ascending == doc order of te_docs concatenation
        for s in range(n_seeds):
            model = train_model(fit_docs, val_docs, Xs, y, n_feat, cfg,
                                 seed=1000 * s + cfg.get("seed0", 0))
            p = predict_docs(model, te_docs, Xs)
            # rank-normalize each seed before averaging (metric is rank-based)
            preds += _rankpct(p)
        return preds / n_seeds

    return fit_predict


def _rankpct(x):
    x = np.asarray(x, float)
    order = np.argsort(np.argsort(x, kind="mergesort"), kind="mergesort")
    return order / max(1, len(x) - 1)


# --------------------------------------------------------------------------- #
#  Re-runnable full-fit + test prediction
# --------------------------------------------------------------------------- #
def fit_full(cols, cfg, n_seeds=4, val_frac=0.15):
    """Train an ensemble on ALL trainval docs. Returns list of (model, mu, sd, ci)."""
    X, y, g, names, _, _ = load_trainval()
    ncol = {n: i for i, n in enumerate(names)}
    ci = [ncol[c] for c in cols]
    slices = doc_slices(g)
    all_docs = slices
    mu = X[:, ci].mean(0); sd = X[:, ci].std(0) + 1e-6
    Xs = ((X[:, ci] - mu) / sd).astype(np.float32)
    rng = np.random.default_rng(cfg.get("seed0", 0))
    models = []
    for s in range(n_seeds):
        perm = rng.permutation(len(all_docs))
        nval = max(6, int(round(val_frac * len(all_docs))))
        val_docs = [all_docs[i] for i in perm[:nval]]
        fit_docs = [all_docs[i] for i in perm[nval:]]
        m = train_model(fit_docs, val_docs, Xs, y, len(ci), cfg, seed=1000 * s)
        models.append(m)
    return {"models": models, "mu": mu, "sd": sd, "ci": ci, "cols": cols}


def predict_test(bundle, split="test"):
    """Score a split with a fit_full bundle. Returns (scores, y, groups)."""
    X, y, g, names, _, _ = load(split)
    ci = bundle["ci"]
    Xs = ((X[:, ci] - bundle["mu"]) / bundle["sd"]).astype(np.float32)
    slices = doc_slices(g)
    acc = np.zeros(len(X), np.float64)
    for m in bundle["models"]:
        p = predict_docs(m, slices, Xs)
        # predict_docs returns concatenated in doc order == token order
        acc += _rankpct(p)
    return acc / len(bundle["models"]), y, g


# --------------------------------------------------------------------------- #
#  Experiment driver
# --------------------------------------------------------------------------- #
def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    reps = int(os.environ.get("EXP3_REPS", "4"))

    X, y, g, names, doc_ids, doc_lens = load_trainval()
    ncol = {n: i for i, n in enumerate(names)}
    base = tpr_at_fpr(X[:, ncol["zmax_w22"]], y)
    print(f"X={X.shape} docs={len(np.unique(g))} device={DEVICE} reps={reps}",
          flush=True)
    print(f"BASELINE zmax_w22 pooled = {base:.4f}", flush=True)
    zmax = X[:, ncol["zmax_w22"]].astype(np.float64)

    base_cfg = dict(ch=48, dropout=0.15, lr=2e-3, wd=1e-4, bs=32,
                    max_ep=60, patience=10, seed0=0)

    variants = {}
    variants["full_d8"] = (list(range(X.shape[1])),
                           {**base_cfg, "dil": (1, 2, 4, 8)})
    variants["full_d16"] = (list(range(X.shape[1])),
                            {**base_cfg, "ch": 56, "dil": (1, 2, 4, 8, 16)})
    variants["raw_d16"] = ([ncol[c] for c in RAW_COLS],
                           {**base_cfg, "ch": 56, "dil": (1, 2, 4, 8, 16)})

    order = ["full_d8", "full_d16", "raw_d16"] if which == "all" else [which]
    results = {}
    best_tag, best_mean, best_oof = None, -1, None
    for tag in order:
        cols, cfg = variants[tag]
        fp = make_fp(X, y, g, cols, cfg, n_seeds=2)
        t0 = time.time()
        r = repeated_oof(X, y, g, fp, n_repeats=reps, k=6, fprs=FPRS)
        print(f"CNN {tag:10s} {fmt(r, base)}   [{time.time()-t0:.0f}s]", flush=True)
        results[tag] = r
        if r[0.001][0] > best_mean:
            best_mean, best_tag, best_oof = r[0.001][0], tag, r["oof"]

    if best_oof is not None:
        np.save("exp3_cnn_oof.npy", best_oof)
        print(f"saved exp3_cnn_oof.npy  (best={best_tag} {best_mean:.4f})",
              flush=True)

        # --- blends with zmax_w22 baseline ---
        zr = _rankpct(zmax)
        cr = _rankpct(best_oof)
        for w in (0.3, 0.5, 0.7):
            blend = (1 - w) * cr + w * zr   # w = weight on zmax
            print(f"BLEND rank cnn+{w:.1f}*zmax  "
                  f"{tpr_at_fpr(blend, y):.4f}  "
                  f"@0.05%={tpr_at_fpr(blend, y, 0.0005):.4f} "
                  f"@0.20%={tpr_at_fpr(blend, y, 0.002):.4f}", flush=True)

        # logistic blend of cnn-logit-rank and zmax, evaluated via OOF-of-OOF
        # (simple 2-feature logreg, grouped OOF to avoid leakage)
        from sklearn.linear_model import LogisticRegression
        F2 = np.column_stack([cr, zr])

        def lr2(trn, te):
            clf = LogisticRegression(C=1.0, max_iter=1000)
            clf.fit(F2[trn], y[trn])
            return clf.decision_function(F2[te])
        rb = repeated_oof(F2, y, g, lr2, n_repeats=reps, k=6, fprs=FPRS)
        print(f"BLEND logreg(cnn,zmax) {fmt(rb, base)}", flush=True)
        if rb[0.001][0] > best_mean:
            np.save("exp3_cnn_oof.npy", rb["oof"])
            print(f"saved blend as exp3_cnn_oof.npy ({rb[0.001][0]:.4f})",
                  flush=True)


if __name__ == "__main__":
    main()
