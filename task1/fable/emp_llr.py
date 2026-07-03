"""Empirically calibrated per-token LLRs for Gumbel / TextSeal channels.

f_wm(u | p-bin) estimated by histogram from labeled watermarked spans
(family-classified by crude span z on the FITTING docs only). Null density of
u is uniform by PRF construction, so LLR = log f_wm.

TextSeal: per-key marginal on ts spans is g = (f_wm + 1)/2  =>  f_wm = 2g - 1.
Joint LR for the dual-key mixture: 0.5*f_wm(u_a) + 0.5*f_wm(u_b).

Everything is per-doc numpy; fit tables per CV fold to stay honest.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SOL = HERE.parent / "solution"
sys.path.insert(0, str(SOL))
sys.path.insert(0, str(SOL / "strategies" / "textseal_gumbel"))
from common import data                      # noqa: E402
import wm_detect as prf                      # noqa: E402
from llr_features import _u_per_key, win_sum_norm  # noqa: E402

F7 = SOL / "common" / "feat_cache" / "Qwen2.5-7B-Instruct"

P_EDGES = np.array([0.0, 0.02, 0.08, 0.2, 0.4, 0.65, 0.85, 1.01])
U_EDGES = np.linspace(0.0, 1.0, 13)          # 12 u-bins
NP_, NU = len(P_EDGES) - 1, len(U_EDGES) - 1


H_EDGES = np.array([0.0, 0.35, 0.75, 1.25, 2.0, 3.0, 99.0])
NH = len(H_EDGES) - 1
KGW_CACHE = SOL / "strategies" / "kgw" / "_cache"


import hashlib as _hashlib
def _uni_mask(vocab=152064, key=1873092841, frac=0.5):
    def hfn(x):
        return int.from_bytes(_hashlib.sha256(np.int64(x)).digest()[:4], "little")
    rng = np.random.default_rng(hfn(key))
    ng = int(frac * vocab)
    m = np.array([True] * ng + [False] * (vocab - ng))
    rng.shuffle(m)
    return m
UNI_MASK = _uni_mask()


def _kgw_keep(t):
    n = len(t); keep = np.zeros(n, bool); seen = set()
    for i in range(3, n):
        ng = (t[i - 3], t[i - 2], t[i - 1], t[i])
        if ng not in seen:
            seen.add(ng); keep[i] = True
    return keep


def load_docs(split):
    rows = data.load(split)
    ent = np.load(F7 / f"{split}.npz")
    kg = list(np.load(KGW_CACHE / f"green_{split}.npz", allow_pickle=True)["gs"])
    docs = []
    for r, gk in zip(rows, kg):
        t = np.asarray(r["token_ids"], np.int64)
        lp = ent[r["document_id"]][:, 1].astype(np.float64)
        H7 = np.maximum(ent[r["document_id"]][:, 0].astype(np.float64), 0.0)
        p = np.exp(np.clip(lp, -20, 0))
        d = {
            "id": r["document_id"], "n": len(t),
            "y": np.asarray(r.get("labels", np.zeros(len(t))), int),
            "p": p,
            "pb": np.clip(np.searchsorted(P_EDGES, p, "right") - 1, 0, NP_ - 1),
            "hb": np.clip(np.searchsorted(H_EDGES, H7, "right") - 1, 0, NH - 1),
            "ug": _u_per_key(t, prf.GUMBEL_NGRAM, prf.GUMBEL_KEY),
            "ua": _u_per_key(t, prf.TS_NGRAM, prf.TS_KEY_A),
            "ub": _u_per_key(t, prf.TS_NGRAM, prf.TS_KEY_B),
            "mg": prf.novelty_mask(t, prf.GUMBEL_NGRAM, "v2"),
            "mt": prf.novelty_mask(t, prf.TS_NGRAM, "v2"),
            "sg": prf.raw_gumbel(t), "st": prf.raw_textseal(t),
            "gk": np.asarray(gk, np.float64), "mk": _kgw_keep(t),
            "gu": UNI_MASK[np.minimum(t, len(UNI_MASK) - 1)].astype(np.float64),
        }
        docs.append(d)
    return docs


def spans_of(lab, val=1):
    lab = np.asarray(lab, int); out = []; i = 0
    while i < len(lab):
        j = i
        while j < len(lab) and lab[j] == lab[i]:
            j += 1
        if lab[i] == val:
            out.append((i, j))
        i = j
    return out


def fit_tables(docs, zmin=2.0):
    """Histogram tables T[p_bin, u_bin] of f_wm density (integrates to 1 per
    p-bin) for gumbel and textseal-key channels."""
    cg = np.ones((NP_, NU)) * 2.0            # dirichlet smoothing
    ct = np.ones((NP_, NU)) * 2.0
    for d in docs:
        for (i, j) in spans_of(d["y"], 1):
            mg = d["mg"][i:j]; mt = d["mt"][i:j]
            zg = ((d["sg"][i:j][mg].mean() - 1.0) / np.sqrt(1.0 / max(mg.sum(), 1))) if mg.any() else -9
            zt = ((d["st"][i:j][mt].mean() - 1.0) / np.sqrt(0.5 / max(mt.sum(), 1))) if mt.any() else -9
            if max(zg, zt) < zmin:
                continue
            if zg >= zt:
                pb = d["pb"][i:j][mg]
                ub = np.clip(np.searchsorted(U_EDGES, d["ug"][i:j][mg], "right") - 1, 0, NU - 1)
                np.add.at(cg, (pb, ub), 1.0)
            else:
                pb = d["pb"][i:j][mt]
                for key in ("ua", "ub"):
                    ub = np.clip(np.searchsorted(U_EDGES, d[key][i:j][mt], "right") - 1, 0, NU - 1)
                    np.add.at(ct, (pb, ub), 0.5)
    def norm(c):
        dens = c / c.sum(axis=1, keepdims=True) * NU   # density (uniform=1)
        return dens
    Tg = norm(cg)
    # textseal marginal g -> f_wm = 2g - 1 (clip)
    Tt = np.clip(2.0 * norm(ct) - 1.0, 0.05, None)
    Tt = Tt / Tt.mean(axis=1, keepdims=True)           # renormalize density

    # --- KGW empirical green rates by H-bin ---
    g1 = np.full(NH, 2.0); n1 = np.full(NH, 8.0)       # wm counts (smoothed @0.25)
    g0 = np.full(NH, 2.0); n0 = np.full(NH, 8.0)       # clean counts
    g1 += 0.25 * 0; g0 += 0.25 * 0
    for d in docs:
        c = (d["y"] == 0) & d["mk"]
        np.add.at(g0, d["hb"][c], d["gk"][c]); np.add.at(n0, d["hb"][c], 1.0)
        for (i, j) in spans_of(d["y"], 1):
            mk = d["mk"][i:j]
            if mk.sum() < 5:
                continue
            zk = (d["gk"][i:j][mk].mean() - 0.25) / np.sqrt(0.1875 / mk.sum())
            if zk > zmin:
                hb = d["hb"][i:j][mk]
                np.add.at(g1, hb, d["gk"][i:j][mk]); np.add.at(n1, hb, 1.0)
    p1 = np.clip(g1 / n1, 0.05, 0.95)
    p0 = np.clip(g0 / n0, 0.05, 0.95)
    return Tg, Tt, (p1, p0)


HALVES = (8, 16, 24, 32, 48)


def null_moments(Tg, Tt):
    """Per p-bin null mean/var of each channel's log-LR (u ~ U(0,1) iid)."""
    lg = np.log(np.maximum(Tg, 1e-3))                      # (NP, NU)
    mu_g = lg.mean(axis=1); var_g = lg.var(axis=1) + 1e-6
    # textseal mixture over independent (ua, ub) bin pairs
    mix = 0.5 * Tt[:, :, None] + 0.5 * Tt[:, None, :]      # (NP, NU, NU)
    lt = np.log(np.maximum(mix, 1e-3))
    mu_t = lt.mean(axis=(1, 2)); var_t = lt.var(axis=(1, 2)) + 1e-6
    return (mu_g, var_g), (mu_t, var_t)


def _centered_win_z(llr, mask, mu0, var0, half):
    """z of windowed sum of (llr - mu0) over masked tokens / sqrt(sum var0)."""
    x = np.where(mask, llr - mu0, 0.0)
    v = np.where(mask, var0, 0.0)
    n = len(x)
    csx = np.concatenate([[0.0], np.cumsum(x)])
    csv = np.concatenate([[0.0], np.cumsum(v)])
    idx = np.arange(n)
    a = np.maximum(0, idx - half); b = np.minimum(n, idx + half + 1)
    return (csx[b] - csx[a]) / np.sqrt(np.maximum(csv[b] - csv[a], 1e-9))


def doc_emp_features(d, Tg, Tt, kgw=None, moments=None):
    if moments is None:
        moments = null_moments(Tg, Tt)
    (mu_g, var_g), (mu_t, var_t) = moments
    pb = d["pb"]
    ubg = np.clip(np.searchsorted(U_EDGES, d["ug"], "right") - 1, 0, NU - 1)
    uba = np.clip(np.searchsorted(U_EDGES, d["ua"], "right") - 1, 0, NU - 1)
    ubb = np.clip(np.searchsorted(U_EDGES, d["ub"], "right") - 1, 0, NU - 1)
    llr_g = np.log(np.maximum(Tg[pb, ubg], 1e-3))
    lr_t = 0.5 * Tt[pb, uba] + 0.5 * Tt[pb, ubb]
    llr_t = np.log(np.maximum(lr_t, 1e-3))
    out = {"ellr_g": np.where(d["mg"], llr_g, 0.0),
           "ellr_t": np.where(d["mt"], llr_t, 0.0)}
    for h in HALVES:
        zg = _centered_win_z(llr_g, d["mg"], mu_g[pb], var_g[pb], h)
        zt = _centered_win_z(llr_t, d["mt"], mu_t[pb], var_t[pb], h)
        out[f"ezg_{h}"] = zg
        out[f"ezt_{h}"] = zt
        out[f"ezmax_{h}"] = np.maximum(zg, zt)
        out[f"ezsum_{h}"] = (zg + zt) / np.sqrt(2.0)
    if kgw is not None:
        p1, p0 = kgw
        hb = d["hb"]
        lk = np.where(d["gk"] > 0.5, np.log(p1[hb] / p0[hb]),
                      np.log((1 - p1[hb]) / (1 - p0[hb])))
        # null moments of the bernoulli LLR per H-bin
        muk = p0 * np.log(p1 / p0) + (1 - p0) * np.log((1 - p1) / (1 - p0))
        vark = (p0 * np.log(p1 / p0) ** 2 +
                (1 - p0) * np.log((1 - p1) / (1 - p0)) ** 2 - muk ** 2) + 1e-6
        for h in (16, 32, 48, 80):
            zk = _centered_win_z(lk, d["mk"], muk[hb], vark[hb], h)
            out[f"ezk_{h}"] = zk
            if f"ezmax_{h}" in out:
                out[f"ez3max_{h}"] = np.maximum(out[f"ezmax_{h}"], zk)
    return out


def build_matrix(docs, Tg, Tt, kgw=None, cols=None):
    rows = []
    moments = null_moments(Tg, Tt)
    for d in docs:
        f = doc_emp_features(d, Tg, Tt, kgw=kgw, moments=moments)
        if cols is None:
            cols = list(f.keys())
        rows.append(np.stack([f[c] for c in cols], 1).astype(np.float32))
    return np.concatenate(rows, 0), cols


if __name__ == "__main__":
    from lab import tpr_at_fpr
    docs = load_docs("train") + load_docs("validation")
    y = np.concatenate([d["y"] for d in docs])
    Tg, Tt, kgw = fit_tables(docs)
    np.set_printoptions(precision=3, suppress=True, linewidth=140)
    print("kgw p1 (wm green rate by H-bin):", kgw[0])
    print("kgw p0 (clean green rate)      :", kgw[1])
    Xe, cols = build_matrix(docs, Tg, Tt, kgw=kgw)
    print("\nfit-on-all (optimistic) single-feature pooled TPR@0.1%:")
    for i, c in enumerate(cols):
        v = tpr_at_fpr(Xe[:, i], y)
        if v > 0.12:
            print(f"  {c:14s}: {v:.4f}")
