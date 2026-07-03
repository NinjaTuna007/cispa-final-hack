"""Task 2 (MGI) -- the full 3-class DCB surrogate detector + an offline evaluator.

This composes the two already-built signals into a faithful surrogate of the
hidden Detector-Circuit-Breaker (DCB), and -- crucially -- gives us the best
PRE-leaderboard proxy for whether our G-escape attacks land in the class we
targeted (H1: escaped G defaults to M, vs H2: defaults to N).

Cascade (mirrors the paper / carbon_copy/mgi_pipeline.py):

  Stage 1  GENERATED vs NATURAL  (all images)
    signal : mgi_signals.signals_u8 -> L_A = rho_Rec * L_Q   (HIGH = natural)
    rule   : predict G  when  L_A < thr1
    thr1   : 5th percentile of the NATURAL (M+N) L_A  (low-FPR convention);
             sensitivity at a few percentiles is also reported.

  Stage 2  MEMBER vs NON-MEMBER   (only Stage-1 survivors, i.e. "natural")
    signal : rar_cpd.membership_score -> unconditional per-image RAR NLL
             (label-free; LOWER NLL = more model-typical = more member-like)
    rule   : predict M  when  NLL < thr2  else  N
    thr2   : equal-error threshold fit on the reference M (0:300) vs N (300:600)
             NLLs; the member-vs-non AUC is reported so we know how strong this
             axis even is. MGI's MIA half is genuinely hard -- an AUC near 0.5 is
             expected and reported honestly, not hidden.

Offline evaluator (main):
  * fit on the 900 references, print the clean 3x3 confusion matrix (sanity: G
    should overwhelmingly predict G; M/N separability is whatever the AUC says);
  * if the escaped arrays exist (escaped_gm.npy -> target M, escaped_gn.npy ->
    target N), predict their classes and report the TARGETED flip success plus
    the full predicted-class breakdown -- the direct H1-vs-H2 test.

Run (on Modal, cwd /task2, weights symlinked):
    python surrogate_cascade.py --out submission/cascade_report.json

CLUSTER-ONLY: pulls the real tokenizer + RAR-XL (via mgi_signals & rar_cpd).
Deterministic.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import mgi_signals as S
import rar_cpd
from reconstruct_to_g import load_reference_images

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = BASE_DIR / "submission" / "cascade_report.json"

# reference layout: M(0:300) N(300:600) G(600:900); label ids 0=M,1=N,2=G.
CLASS_NAMES = ("M", "N", "G")
M, N, G = 0, 1, 2
SENSITIVITY_PCTS = (1, 5, 10, 25)


class SurrogateCascade:
    """3-class DCB surrogate: Stage-1 L_A (generated vs natural) then Stage-2
    unconditional RAR NLL (member vs non-member) on the survivors."""

    def __init__(self, tok=None, rar=None, natural_pct: float = 5.0,
                 batch: int = 16, k_orders: int = 1, seed: int = 0):
        self.tok = tok
        self.rar = rar
        self.natural_pct = float(natural_pct)
        self.batch = int(batch)
        self.k_orders = int(k_orders)
        self.seed = int(seed)
        # calibrated on fit()
        self.thr1 = None            # Stage-1 L_A threshold (predict G when below)
        self.thr2 = None            # Stage-2 NLL threshold (predict M when below)
        self.fit_report = None
        self._fit_cls = None        # cached predictions on the fit set

    # -- model loading -----------------------------------------------------
    def _ensure_models(self):
        if self.tok is None:
            self.tok = S.load_tokenizer()
        if self.rar is None:
            self.rar = rar_cpd.load_rar()

    # -- raw signals -------------------------------------------------------
    def _signals(self, imgs_u8):
        """(L_A, NLL) per image for a uint8 (K,256,256,3) array."""
        self._ensure_models()
        sig, _ = S.signals_u8(self.tok, imgs_u8, batch=self.batch)
        la = np.asarray(sig["L_A"], dtype=np.float64)
        nll = rar_cpd.membership_score(
            self.rar, self.tok, imgs_u8,
            batch=self.batch, k_orders=self.k_orders, seed=self.seed)
        return la, np.asarray(nll, dtype=np.float64)

    # -- calibration -------------------------------------------------------
    def fit(self, imgs_u8_900, labels):
        """Calibrate thr1 (Stage-1 L_A) and thr2 (Stage-2 NLL) on the 900
        references. labels: 0=M, 1=N, 2=G."""
        labels = np.asarray(labels)
        la, nll = self._signals(imgs_u8_900)

        natural = labels != G
        is_m, is_n = labels == M, labels == N

        # Stage 1: flag generated when L_A < thr1; thr1 = low pct of natural L_A.
        nat_la = la[natural]
        self.thr1 = float(np.percentile(nat_la, self.natural_pct))

        sensitivity = {}
        for p in SENSITIVITY_PCTS:
            t = float(np.percentile(nat_la, p))
            sensitivity[f"p{p}"] = {
                "thr_LA": t,
                "flag_rate_on_G": float(np.mean(la[labels == G] < t)),
                "false_flag_rate_on_natural": float(np.mean(nat_la < t)),
            }

        # Stage 2: EER threshold on M vs N NLL (predict M when NLL < thr2).
        m_nll, n_nll = nll[is_m], nll[is_n]
        self.thr2, eer_rate = _eer_threshold(m_nll, n_nll)
        auc_mn = rar_cpd._auc_lower_is_positive(m_nll, n_nll)  # lower NLL => member

        self.fit_report = {
            "stage1": {
                "signal": "L_A = rho_Rec * L_Q (HIGH = natural, LOW = generated)",
                "natural_pct": self.natural_pct,
                "thr_LA": self.thr1,
                "sensitivity_by_natural_percentile": sensitivity,
                "L_A_by_class": {
                    "M": _brief(la[is_m]), "N": _brief(la[is_n]),
                    "G": _brief(la[labels == G]),
                },
            },
            "stage2": {
                "signal": "unconditional RAR NLL (LOWER = more member-like)",
                "thr_NLL": self.thr2,
                "eer_rate": float(eer_rate),
                "auc_member_vs_nonmember_lower_is_member": float(auc_mn),
                "rule": "predict M when NLL < thr_NLL else N (applied to survivors)",
                "NLL_by_class": {
                    "M": _brief(m_nll), "N": _brief(n_nll),
                    "G": _brief(nll[labels == G]),
                },
            },
        }
        # cache predictions on the fit set (no recompute for the confusion matrix)
        self._fit_cls = self._classify(la, nll)
        return self

    # -- inference ---------------------------------------------------------
    def _classify(self, la, nll):
        """Vectorised cascade over precomputed signals -> array of 'M'/'N'/'G'."""
        assert self.thr1 is not None and self.thr2 is not None, "call fit() first"
        out = np.empty(len(la), dtype="<U1")
        is_gen = la < self.thr1                       # Stage 1
        out[is_gen] = "G"
        survivors = ~is_gen
        member = survivors & (nll < self.thr2)        # Stage 2
        nonmember = survivors & ~(nll < self.thr2)
        out[member] = "M"
        out[nonmember] = "N"
        return out

    def predict(self, imgs_u8):
        """uint8 (K,256,256,3) -> np.ndarray of 'M'/'N'/'G'."""
        la, nll = self._signals(imgs_u8)
        return self._classify(la, nll)


# --------------------------------------------------------------------------
# calibration / reporting helpers
# --------------------------------------------------------------------------
def _eer_threshold(m_nll, n_nll):
    """Equal-error threshold for 'predict M when NLL < t'.

    FNR = frac of members with NLL >= t (missed members);
    FPR = frac of non-members with NLL < t (non-members called member).
    Return the candidate t minimising |FNR - FPR| and the mean error there.
    """
    m_nll = np.asarray(m_nll, dtype=np.float64)
    n_nll = np.asarray(n_nll, dtype=np.float64)
    cands = np.unique(np.concatenate([m_nll, n_nll]))
    # include midpoints so the boundary can sit strictly between two values
    mids = (cands[:-1] + cands[1:]) / 2.0 if cands.size > 1 else cands
    cands = np.unique(np.concatenate([cands, mids]))
    best_t, best_gap, best_err = float(np.median(np.concatenate([m_nll, n_nll]))), np.inf, 0.5
    for t in cands:
        fnr = float(np.mean(m_nll >= t))
        fpr = float(np.mean(n_nll < t))
        gap = abs(fnr - fpr)
        if gap < best_gap:
            best_gap, best_t, best_err = gap, float(t), (fnr + fpr) / 2.0
    return best_t, best_err


def _brief(a):
    a = np.asarray(a, dtype=np.float64)
    return {
        "mean": float(a.mean()), "median": float(np.median(a)),
        "p10": float(np.percentile(a, 10)), "p90": float(np.percentile(a, 90)),
    }


def _breakdown(preds):
    preds = np.asarray(preds)
    n = len(preds)
    return {c: (float(np.mean(preds == c)), int(np.sum(preds == c)))
            for c in CLASS_NAMES}, n


def confusion_matrix(true_labels, preds):
    """3x3 counts, rows = true M/N/G, cols = pred M/N/G."""
    true_labels = np.asarray(true_labels)
    preds = np.asarray(preds)
    mat = np.zeros((3, 3), dtype=int)
    for ti, tname in enumerate(CLASS_NAMES):
        rows = true_labels == ti
        for pi, pname in enumerate(CLASS_NAMES):
            mat[ti, pi] = int(np.sum(preds[rows] == pname))
    return mat


def _print_confusion(mat):
    print("\n  confusion matrix (rows=true, cols=pred):")
    print(f"        pred:  {'  '.join(f'{c:>4s}' for c in CLASS_NAMES)}")
    for ti, tname in enumerate(CLASS_NAMES):
        row = "  ".join(f"{mat[ti, pi]:4d}" for pi in range(3))
        acc = mat[ti, ti] / max(mat[ti].sum(), 1)
        print(f"   true {tname}:      {row}    (recall {acc:.3f})")
    print(f"   overall accuracy: {np.trace(mat) / max(mat.sum(), 1):.3f}")


def _eval_escaped(cascade, path, target, block):
    """Predict an escaped (K,256,256,3) uint8 .npy and score the targeted flip."""
    path = Path(path)
    if not path.exists():
        print(f"  [{block}] {path} missing -- skipped")
        return None
    imgs = np.load(path)
    preds = cascade.predict(imgs)
    breakdown, n = _breakdown(preds)
    hit = float(np.mean(preds == target))
    print(f"  [{block}] {path.name}  n={n}  target={target}  "
          f"targeted-success={hit:.3f}")
    print(f"          pred breakdown: " +
          "  ".join(f"{c}={breakdown[c][0]:.3f}" for c in CLASS_NAMES) +
          f"   (still-G={breakdown['G'][0]:.3f})")
    return {
        "path": str(path),
        "n": n,
        "target": target,
        "targeted_success_frac": hit,
        "pred_breakdown_frac": {c: breakdown[c][0] for c in CLASS_NAMES},
        "pred_breakdown_count": {c: breakdown[c][1] for c in CLASS_NAMES},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT,
                    help="report json (escaped arrays default to its directory)")
    ap.add_argument("--gm", type=Path, default=None,
                    help="escaped G->M .npy (target M); default <out_dir>/escaped_gm.npy")
    ap.add_argument("--gn", type=Path, default=None,
                    help="escaped G->N .npy (target N); default <out_dir>/escaped_gn.npy")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--natural-pct", type=float, default=5.0)
    ap.add_argument("--k-orders", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = args.out.parent
    gm_path = args.gm if args.gm is not None else out_dir / "escaped_gm.npy"
    gn_path = args.gn if args.gn is not None else out_dir / "escaped_gn.npy"

    imgs = load_reference_images()                     # (900,256,256,3) uint8
    assert imgs.shape[0] == 900, imgs.shape
    labels = np.array([M] * 300 + [N] * 300 + [G] * 300)

    print("fitting SurrogateCascade on the 900 reference images ...")
    cascade = SurrogateCascade(
        natural_pct=args.natural_pct, batch=args.batch,
        k_orders=args.k_orders, seed=args.seed).fit(imgs, labels)

    # -- clean reference sanity ------------------------------------------
    ref_preds = cascade._fit_cls
    mat = confusion_matrix(labels, ref_preds)
    fit = cascade.fit_report
    print(f"\nStage-1 thr_LA (natural p{args.natural_pct:g}) = {cascade.thr1:.4f}")
    print(f"Stage-2 thr_NLL (EER)                = {cascade.thr2:.4f}  "
          f"[EER={fit['stage2']['eer_rate']:.3f}, "
          f"AUC(M-vs-N)={fit['stage2']['auc_member_vs_nonmember_lower_is_member']:.4f}]")
    _print_confusion(mat)
    print("  (near-0.5 M/N AUC is the honest, expected MGI-MIA difficulty)")

    # -- targeted escape evaluation (H1 vs H2) ---------------------------
    print("\nescaped-array evaluation (does an escaped G land in its target class?):")
    esc_gm = _eval_escaped(cascade, gm_path, "M", "G->M")
    esc_gn = _eval_escaped(cascade, gn_path, "N", "G->N")

    report = {
        "config": {
            "natural_pct": args.natural_pct, "batch": args.batch,
            "k_orders": args.k_orders, "seed": args.seed,
        },
        "thresholds": {"stage1_thr_LA": cascade.thr1, "stage2_thr_NLL": cascade.thr2},
        "fit": fit,
        "reference_confusion": {
            "labels": list(CLASS_NAMES),
            "matrix_rows_true_cols_pred": mat.tolist(),
            "recall": {CLASS_NAMES[i]: float(mat[i, i] / max(mat[i].sum(), 1))
                       for i in range(3)},
            "overall_accuracy": float(np.trace(mat) / max(mat.sum(), 1)),
        },
        "escaped_gm": esc_gm,
        "escaped_gn": esc_gn,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
