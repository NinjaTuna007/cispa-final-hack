"""Experiment 21: scale the TCN (exp20) — more seeds + wider receptive field.

Same E-arm features and 4-repeat paired grouped-OOF protocol as exp20_tcn.py.
Variants per fold (features built once, same internal val split for all):
  A4   : arch d16 (ch=56, dil 1..16, RF~125), 4 seeds       [exp20 arch, 2->4 seeds]
  B4   : arch d32 (ch=64, dil 1..32, RF~250), 4 seeds       [spans go up to 320]
  AB8  : rank-avg ensemble of all 8 models (both archs)
The lgbm E-arm per-repeat OOFs are reused from exp20_oofs.npz (identical fold
partitions: rng = default_rng(rep), perm over uniq groups, fold i%6) so blends
stay paired.

Reports TCN-alone OOF (raw + smooth4) per variant and rank-blend with the lgbm
arm at w in {0.5,0.6,0.7,0.8}. Full-fit: fit_full_tcn2() + predict_test_tcn2()
(6+ seeds across archs, tables on all 180) — run separately via run_tcn2_test.py
only if the OOF beats exp20's 0.3419.
"""
from __future__ import annotations
import os, time
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from lab import load_trainval, load, tpr_at_fpr, smooth_doc, doc_slices
import emp_llr, argmax_llr, kgw_llr
from exp3_cnn import train_model, predict_docs, docs_in, _rankpct, DEVICE
from exp20_tcn import _setup, _sanitize, VAL_FRAC

FPRS = (0.001, 0.0005, 0.002)

CFG_A = dict(ch=56, dropout=0.15, lr=2e-3, wd=1e-4, bs=32,
             max_ep=50, patience=8, seed0=0, dil=(1, 2, 4, 8, 16))
CFG_B = dict(ch=64, dropout=0.15, lr=2e-3, wd=1e-4, bs=32,
             max_ep=50, patience=8, seed0=0, dil=(1, 2, 4, 8, 16, 32))
ARCHS = {"A": CFG_A, "B": CFG_B}
N_SEEDS = 4
VARIANTS = ("A4", "B4", "AB8")


def _fold_preds(XE, y, slices, trn, te):
    """Train N_SEEDS models of each arch on this fold; return dict of
    per-variant rank-avg predictions over te. Same std + internal-val split
    convention as exp20 (so arch-A seeds 0,1 reproduce exp20's TCN)."""
    XE = _sanitize(XE)
    mu = XE[trn].mean(0); sd = XE[trn].std(0) + 1e-6
    Xs = np.clip((XE - mu) / sd, -8.0, 8.0).astype(np.float32)
    tr_docs = docs_in(trn, slices)
    te_docs = docs_in(te, slices)
    rng = np.random.default_rng(len(trn))          # seed0=0 for both archs
    perm = rng.permutation(len(tr_docs))
    nval = max(4, int(round(VAL_FRAC * len(tr_docs))))
    val_docs = [tr_docs[i] for i in perm[:nval]]
    fit_docs = [tr_docs[i] for i in perm[nval:]]

    seed_preds = {a: [] for a in ARCHS}
    for a, cfg in ARCHS.items():
        for s in range(N_SEEDS):
            model = train_model(fit_docs, val_docs, Xs, y, XE.shape[1], cfg,
                                seed=1000 * s + cfg["seed0"])
            seed_preds[a].append(_rankpct(predict_docs(model, te_docs, Xs)))
    return {"A4": np.mean(seed_preds["A"], 0),
            "B4": np.mean(seed_preds["B"], 0),
            "AB8": np.mean(seed_preds["A"] + seed_preds["B"], 0)}


def run(n_repeats=4, k=6):
    X, y, g, names, DOCS, Xk, _ = _setup()
    slices = doc_slices(g)
    uniq = np.unique(g)
    z = np.load("exp20_oofs.npz")
    lgbm_oofs = list(z["lgbm"])
    assert len(lgbm_oofs) >= n_repeats and lgbm_oofs[0].shape == y.shape
    print(f"X={X.shape} docs={len(DOCS)} device={DEVICE} reps={n_repeats} "
          f"variants={VARIANTS} seeds/arch={N_SEEDS}", flush=True)

    oofs = {v: [] for v in VARIANTS}
    for rep in range(n_repeats):
        t0 = time.time()
        rng = np.random.default_rng(rep)
        perm = rng.permutation(uniq)
        fold_of = {gg: i % k for i, gg in enumerate(perm)}
        fid = np.array([fold_of[gg] for gg in g])
        docfold = np.array([fold_of[uniq[i]] for i in range(len(DOCS))])
        cur = {v: np.zeros(len(y)) for v in VARIANTS}
        for f in range(k):
            trn = np.where(fid != f)[0]; te = np.where(fid == f)[0]
            fit_docs = [DOCS[i] for i in range(len(DOCS)) if docfold[i] != f]
            Tg, Tt, kgw = emp_llr.fit_tables(fit_docs)
            Xe, _ = emp_llr.build_matrix(DOCS, Tg, Tt, kgw=kgw)
            tabs = argmax_llr.fit_match_tables(fit_docs)
            Xm, _ = argmax_llr.build_matrix(DOCS, tabs)
            XE = np.concatenate([X, Xe, Xm, Xk], 1)
            fp = _fold_preds(XE, y, slices, trn, te)
            for v in VARIANTS:
                cur[v][te] = fp[v]
        for v in VARIANTS:
            oofs[v].append(cur[v])
        msg = " ".join(f"{v}={tpr_at_fpr(smooth_doc(cur[v], g, 4), y):.4f}"
                       for v in VARIANTS)
        print(f"rep{rep} [{time.time()-t0:.0f}s] sm4: {msg}", flush=True)

    np.savez_compressed("exp21_oofs.npz",
                        **{v: np.stack(oofs[v]) for v in VARIANTS})

    def summ(oo, post):
        rows = {fp: [] for fp in FPRS}
        for o in oo:
            s = post(o) if post else o
            for fp in FPRS:
                rows[fp].append(tpr_at_fpr(s, y, fp))
        return {fp: (float(np.mean(v)), float(np.std(v))) for fp, v in rows.items()}

    def line(tag, d):
        m, s = d[0.001]
        return (f"{tag:18s} @0.1%={m:.4f} ± {s:.4f}  "
                f"@0.05%={d[0.0005][0]:.4f}  @0.2%={d[0.002][0]:.4f}")

    print("\n==== TCN alone ====")
    for v in VARIANTS:
        print(line(f"{v} raw", summ(oofs[v], None)))
        print(line(f"{v} sm4", summ(oofs[v], lambda o: smooth_doc(o, g, 4))))

    print("\n==== paired rank-blend (1-w)*lgbmE + w*TCN (both sm4) ====")
    best = (-1.0, 0.0, None, None)
    for v in VARIANTS:
        for w in (0.5, 0.6, 0.7, 0.8):
            vals = {fp: [] for fp in FPRS}
            for oT, oE in zip(oofs[v], lgbm_oofs):
                rT = _rankpct(smooth_doc(oT, g, 4))
                rE = _rankpct(smooth_doc(oE, g, 4))
                bl = (1 - w) * rE + w * rT
                for fp in FPRS:
                    vals[fp].append(tpr_at_fpr(bl, y, fp))
            m = float(np.mean(vals[0.001])); s = float(np.std(vals[0.001]))
            if m > best[0]:
                best = (m, s, v, w)
            print(f"  {v:4s} w={w:.1f}  @0.1%={m:.4f} ± {s:.4f}  "
                  f"@0.05%={np.mean(vals[0.0005]):.4f}  "
                  f"@0.2%={np.mean(vals[0.002]):.4f}", flush=True)
    print(f"\nARGMAX: {best[2]} w={best[3]:.1f}  @0.1%={best[0]:.4f} ± {best[1]:.4f}"
          f"   (exp20 ref: 0.3419 at w=0.7; gate = beat by >=0.004)", flush=True)


# --------------------------------------------------------------------------- #
#  Full-fit + test (run via run_tcn2_test.py only if the OOF gate passes)
# --------------------------------------------------------------------------- #
def fit_full_tcn2(seeds_per_arch=4, val_frac=0.15):
    """Tables on ALL 180, train seeds_per_arch models of each arch (8 total)."""
    X, y, g, names, DOCS, Xk, kcols = _setup()
    Tg, Tt, kgw = emp_llr.fit_tables(DOCS)
    tabs = argmax_llr.fit_match_tables(DOCS)
    Xe, ecols = emp_llr.build_matrix(DOCS, Tg, Tt, kgw=kgw)
    Xm, mcols = argmax_llr.build_matrix(DOCS, tabs)
    XE = _sanitize(np.concatenate([X, Xe, Xm, Xk], 1))
    mu = XE.mean(0); sd = XE.std(0) + 1e-6
    Xs = np.clip((XE - mu) / sd, -8.0, 8.0).astype(np.float32)
    slices = doc_slices(g)
    models = []
    for a, cfg in ARCHS.items():
        rng = np.random.default_rng(cfg["seed0"])
        for s in range(seeds_per_arch):
            perm = rng.permutation(len(slices))
            nval = max(6, int(round(val_frac * len(slices))))
            val_docs = [slices[i] for i in perm[:nval]]
            fit_docs = [slices[i] for i in perm[nval:]]
            m = train_model(fit_docs, val_docs, Xs, y, XE.shape[1], cfg,
                            seed=1000 * s)
            models.append(m)
    return {"models": models, "mu": mu, "sd": sd,
            "Tg": Tg, "Tt": Tt, "kgw": kgw, "tabs": tabs,
            "ecols": ecols, "mcols": mcols, "kcols": kcols}


def predict_test_tcn2(bundle, split="test"):
    """Rank-avg over all models. Same alignment/checks as exp20."""
    Xte, yte, gte, _, te_ids, te_lens = load(split)
    TDOCS = emp_llr.load_docs(split)
    argmax_llr.attach_argmax(TDOCS, {d["id"]: split for d in TDOCS})
    kgw_llr.attach_kgw_mass(TDOCS, {d["id"]: split for d in TDOCS})
    Xe_t, _ = emp_llr.build_matrix(TDOCS, bundle["Tg"], bundle["Tt"],
                                   kgw=bundle["kgw"], cols=bundle["ecols"])
    Xm_t, _ = argmax_llr.build_matrix(TDOCS, bundle["tabs"], cols=bundle["mcols"])
    Xk_t, _ = kgw_llr.build_matrix(TDOCS, cols=bundle["kcols"])
    XE_t = _sanitize(np.concatenate([Xte, Xe_t, Xm_t, Xk_t], 1))
    assert [d["id"] for d in TDOCS] == list(te_ids)
    Xs = np.clip((XE_t - bundle["mu"]) / bundle["sd"], -8.0, 8.0).astype(np.float32)
    slices = doc_slices(gte)
    acc = np.zeros(len(XE_t), np.float64)
    for m in bundle["models"]:
        acc += _rankpct(predict_docs(m, slices, Xs))
    return acc / len(bundle["models"]), yte, gte


if __name__ == "__main__":
    reps = int(os.environ.get("EXP21_REPS", "4"))
    run(n_repeats=reps)
