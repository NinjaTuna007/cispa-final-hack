"""Experiment 2: generative HMM fusion (forward-backward posterior).

States: 0=clean, 1=gumbel, 2=textseal, 3=kgw, 4=unigram.
Channel emissions (conditionally independent given state), expressed as
log-likelihood RATIOS vs clean, so clean state has LLR 0 for every channel:

  gumbel PRF s (novel tokens only): exp-tilt of Exp(1):  LLR = th*s + ln(1-th),
      th fitted per entropy-bin by matching the wm-span mean (th = 1 - 1/mean).
  textseal PRF s (novel only): s ~ Gamma(2, rate 2) null; tilt th:
      LLR = th*s + 2 ln((2-th)/2), th = 2 - 2/mean.
  kgw green bit (dedup'd 4-grams only): Bernoulli p0 (empirical clean) vs
      p1(H-bin) fitted on kgw spans.
  unigram green bit: Bernoulli p0 vs p1(H-bin) fitted on unigram spans.

Cross-channel: a family's watermark doesn't touch other families' channels, so
other channels' LLR = 0 in that state. Family assignment of labeled spans for
fitting = argmax crude span-level z (with min z 1.0, else span excluded from
emission fitting but still counts for transitions).

Transitions fitted from labeled runs. Score = 1 - P(clean | doc).
Evaluation: repeated grouped-document OOF, pooled TPR@0.1%FPR.
"""
from __future__ import annotations
import sys, json, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SOL = HERE.parent / "solution"
sys.path.insert(0, str(SOL))
sys.path.insert(0, str(SOL / "strategies" / "textseal_gumbel"))
from common import data                      # noqa: E402
import wm_detect as prf                      # noqa: E402
from lab import tpr_at_fpr                   # noqa: E402

FEAT = SOL / "common" / "feat_cache"
KGW_CACHE = SOL / "strategies" / "kgw" / "_cache"
ENT_MODEL = "Qwen2.5-0.5B-Instruct"

H_EDGES = np.array([0.0, 0.35, 0.75, 1.25, 2.0, 3.0, 99.0])
NB = len(H_EDGES) - 1
FAMS = ["gumbel", "textseal", "kgw", "unigram"]


# ------------------------------ channel prep ------------------------------ #
import hashlib
def _uni_mask(vocab=152064, key=1873092841, frac=0.5):
    def hfn(x):
        return int.from_bytes(hashlib.sha256(np.int64(x)).digest()[:4], "little")
    rng = np.random.default_rng(hfn(key))
    ng = int(frac * vocab)
    m = np.array([True] * ng + [False] * (vocab - ng))
    rng.shuffle(m)
    return m
UNI_MASK = _uni_mask()


def kgw_keep(t):
    n = len(t); keep = np.zeros(n, bool); seen = set()
    for i in range(3, n):
        ng = (t[i - 3], t[i - 2], t[i - 1], t[i])
        if ng not in seen:
            seen.add(ng); keep[i] = True
    return keep


def load_docs(split):
    rows = data.load(split)
    ent = np.load(FEAT / ENT_MODEL / f"{split}.npz")
    kg = list(np.load(KGW_CACHE / f"green_{split}.npz", allow_pickle=True)["gs"])
    docs = []
    for r, g in zip(rows, kg):
        t = np.asarray(r["token_ids"], np.int64)
        d = {
            "id": r["document_id"],
            "n": len(t),
            "y": np.asarray(r.get("labels", np.zeros(len(t))), int),
            "sg": prf.raw_gumbel(t),
            "st": prf.raw_textseal(t),
            "mg": prf.novelty_mask(t, prf.GUMBEL_NGRAM, "v2").astype(bool),
            "mt": prf.novelty_mask(t, prf.TS_NGRAM, "v2").astype(bool),
            "gk": np.asarray(g, np.float64),
            "mk": kgw_keep(t),
            "gu": UNI_MASK[np.minimum(t, len(UNI_MASK) - 1)].astype(np.float64),
            "H": ent[r["document_id"]][:, 0].astype(np.float64),
        }
        d["hb"] = np.clip(np.searchsorted(H_EDGES, d["H"], "right") - 1, 0, NB - 1)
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


def classify_span(d, i, j):
    """Crude family z's for span [i,j)."""
    n = j - i
    zs = {}
    m = d["mg"][i:j]
    zs["gumbel"] = ((d["sg"][i:j][m].mean() - 1.0) / np.sqrt(1.0 / max(m.sum(), 1))) if m.any() else -9
    m = d["mt"][i:j]
    zs["textseal"] = ((d["st"][i:j][m].mean() - 1.0) / np.sqrt(0.5 / max(m.sum(), 1))) if m.any() else -9
    m = d["mk"][i:j]
    zs["kgw"] = ((d["gk"][i:j][m].mean() - 0.25) / np.sqrt(0.1875 / max(m.sum(), 1))) if m.any() else -9
    zs["unigram"] = (d["gu"][i:j].mean() - 0.5) / np.sqrt(0.25 / n)
    return zs


# ------------------------------ model fitting ----------------------------- #
def fit_model(docs, min_assign_z=1.0):
    """Fit emissions + transitions from labeled docs."""
    # collect clean stats and per-family per-bin stats
    acc = {f: {"s_sum": np.zeros(NB), "s_cnt": np.zeros(NB),
               "g_sum": np.zeros(NB), "g_cnt": np.zeros(NB)} for f in FAMS}
    clean = {"gk_sum": 0.0, "gk_cnt": 0.0, "gu_sum": np.zeros(NB), "gu_cnt": np.zeros(NB),
             "sg_sum": np.zeros(NB), "sg_cnt": np.zeros(NB),
             "st_sum": np.zeros(NB), "st_cnt": np.zeros(NB)}
    n_span = {f: 0 for f in FAMS}
    span_lens = {f: [] for f in FAMS}
    tot_clean_tok = 0; tot_spans = 0

    for d in docs:
        y = d["y"]; hb = d["hb"]
        c = (y == 0)
        tot_clean_tok += int(c.sum())
        m = c & d["mk"]
        clean["gk_sum"] += d["gk"][m].sum(); clean["gk_cnt"] += m.sum()
        for b in range(NB):
            mb = c & (hb == b)
            clean["gu_sum"][b] += d["gu"][mb].sum(); clean["gu_cnt"][b] += mb.sum()
            mg = mb & d["mg"]
            clean["sg_sum"][b] += d["sg"][mg].sum(); clean["sg_cnt"][b] += mg.sum()
            mt = mb & d["mt"]
            clean["st_sum"][b] += d["st"][mt].sum(); clean["st_cnt"][b] += mt.sum()
        for (i, j) in spans_of(y, 1):
            tot_spans += 1
            zs = classify_span(d, i, j)
            fam = max(zs, key=zs.get)
            if zs[fam] < min_assign_z:
                continue
            n_span[fam] += 1; span_lens[fam].append(j - i)
            a = acc[fam]
            sel = np.zeros(d["n"], bool); sel[i:j] = True
            if fam == "gumbel":
                m = sel & d["mg"]
                np.add.at(a["s_sum"], hb[m], d["sg"][m]); np.add.at(a["s_cnt"], hb[m], 1)
            elif fam == "textseal":
                m = sel & d["mt"]
                np.add.at(a["s_sum"], hb[m], d["st"][m]); np.add.at(a["s_cnt"], hb[m], 1)
            elif fam == "kgw":
                m = sel & d["mk"]
                np.add.at(a["g_sum"], hb[m], d["gk"][m]); np.add.at(a["g_cnt"], hb[m], 1)
            else:
                np.add.at(a["g_sum"], hb[sel], d["gu"][sel]); np.add.at(a["g_cnt"], hb[sel], 1)

    model = {"clean": {}, "fam": {}}
    # clean null params (empirical, guards against text-dependent null)
    model["clean"]["p_kgw"] = clean["gk_sum"] / max(clean["gk_cnt"], 1)
    model["clean"]["p_uni"] = np.where(clean["gu_cnt"] > 50,
                                       clean["gu_sum"] / np.maximum(clean["gu_cnt"], 1), 0.5)
    model["clean"]["mu_g"] = np.where(clean["sg_cnt"] > 50,
                                      clean["sg_sum"] / np.maximum(clean["sg_cnt"], 1), 1.0)
    model["clean"]["mu_t"] = np.where(clean["st_cnt"] > 50,
                                      clean["st_sum"] / np.maximum(clean["st_cnt"], 1), 1.0)

    for f in FAMS:
        a = acc[f]
        if f in ("gumbel", "textseal"):
            mu = np.where(a["s_cnt"] > 30, a["s_sum"] / np.maximum(a["s_cnt"], 1), 1.0)
            mu = np.maximum(mu, 1.0 + 1e-6)   # tilt >= 0
            if f == "gumbel":
                th = 1.0 - 1.0 / mu
                model["fam"][f] = {"th": np.clip(th, 0, 0.95)}
            else:
                th = 2.0 - 2.0 / mu
                model["fam"][f] = {"th": np.clip(th, 0, 1.9)}
        else:
            p0 = model["clean"]["p_kgw"] if f == "kgw" else model["clean"]["p_uni"]
            base = 0.25 if f == "kgw" else 0.5
            p1 = np.where(a["g_cnt"] > 30, a["g_sum"] / np.maximum(a["g_cnt"], 1), base)
            model["fam"][f] = {"p1": np.clip(p1, 0.02, 0.98)}

    # transitions
    mean_len = {f: (np.mean(span_lens[f]) if span_lens[f] else 60.0) for f in FAMS}
    p_enter = tot_spans / max(tot_clean_tok, 1)          # clean -> some wm
    fam_prob = {f: (n_span[f] + 1) / (sum(n_span.values()) + 4) for f in FAMS}
    model["trans"] = {"p_enter": p_enter, "fam_prob": fam_prob,
                      "p_exit": {f: 1.0 / max(mean_len[f], 5.0) for f in FAMS}}
    model["stats"] = {"n_span": n_span, "mean_len": mean_len}
    return model


# ------------------------------ decoding ---------------------------------- #
def doc_llr(d, model):
    """(n,4) per-token LLR of each family state vs clean."""
    n = d["n"]; hb = d["hb"]
    L = np.zeros((n, 4))
    cl = model["clean"]
    # gumbel
    th = model["fam"]["gumbel"]["th"][hb]
    lg = th * d["sg"] + np.log1p(-th)
    L[:, 0] = np.where(d["mg"], lg, 0.0)
    # textseal
    th = model["fam"]["textseal"]["th"][hb]
    lt = th * d["st"] + 2.0 * np.log((2.0 - th) / 2.0)
    L[:, 1] = np.where(d["mt"], lt, 0.0)
    # kgw
    p0 = np.clip(cl["p_kgw"], 0.02, 0.98)
    p1 = model["fam"]["kgw"]["p1"][hb]
    lk = np.where(d["gk"] > 0.5, np.log(p1 / p0), np.log((1 - p1) / (1 - p0)))
    L[:, 2] = np.where(d["mk"], lk, 0.0)
    # unigram
    p0 = np.clip(cl["p_uni"][hb], 0.02, 0.98)
    p1 = model["fam"]["unigram"]["p1"][hb]
    lu = np.where(d["gu"] > 0.5, np.log(p1 / p0), np.log((1 - p1) / (1 - p0)))
    L[:, 3] = lu
    return L


def forward_backward(d, model, llr_scale=1.0):
    n = d["n"]
    L = doc_llr(d, model) * llr_scale          # (n,4)
    logB = np.concatenate([np.zeros((n, 1)), L], axis=1)   # clean LLR=0
    tr = model["trans"]
    K = 5
    A = np.zeros((K, K))
    pe = min(tr["p_enter"], 0.2)
    A[0, 0] = 1 - pe
    for k, f in enumerate(FAMS):
        A[0, k + 1] = pe * tr["fam_prob"][f]
        px = min(tr["p_exit"][f], 0.5)
        A[k + 1, 0] = px
        A[k + 1, k + 1] = 1 - px
    logA = np.log(np.maximum(A, 1e-12))
    logpi = np.log(np.array([0.98] + [0.005] * 4))

    # forward
    la = np.zeros((n, K))
    la[0] = logpi + logB[0]
    for i in range(1, n):
        la[i] = logB[i] + _lse_mat(la[i - 1][:, None] + logA)
    # backward
    lb = np.zeros((n, K))
    for i in range(n - 2, -1, -1):
        lb[i] = _lse_mat((logA + (logB[i + 1] + lb[i + 1])[None, :]).T)
    lp = la + lb
    lp -= lp.max(axis=1, keepdims=True)
    p = np.exp(lp); p /= p.sum(axis=1, keepdims=True)
    return 1.0 - p[:, 0]


def _lse_mat(M):
    """logsumexp over rows (axis=0) of (K,K) -> (K,)."""
    mx = M.max(axis=0)
    return mx + np.log(np.exp(M - mx[None, :]).sum(axis=0))


# ------------------------------ evaluation -------------------------------- #
def oof_eval(docs, n_repeats=4, k=6, llr_scale=1.0, min_assign_z=1.0):
    ids = np.arange(len(docs))
    reps = []
    for rep in range(n_repeats):
        rng = np.random.default_rng(rep)
        perm = rng.permutation(ids)
        fold = {dd: i % k for i, dd in enumerate(perm)}
        scores, ys = [], []
        for fdx in range(k):
            tr_docs = [docs[i] for i in ids if fold[i] != fdx]
            te_docs = [docs[i] for i in ids if fold[i] == fdx]
            model = fit_model(tr_docs, min_assign_z)
            for d in te_docs:
                scores.append(forward_backward(d, model, llr_scale))
                ys.append(d["y"])
        s = np.concatenate(scores); yy = np.concatenate(ys)
        reps.append((tpr_at_fpr(s, yy, 0.001), tpr_at_fpr(s, yy, 0.0005),
                     tpr_at_fpr(s, yy, 0.002)))
    reps = np.array(reps)
    return reps.mean(0), reps.std(0)


if __name__ == "__main__":
    t0 = time.time()
    docs = load_docs("train") + load_docs("validation")
    print(f"loaded {len(docs)} docs in {time.time()-t0:.0f}s", flush=True)

    model = fit_model(docs)
    print("fit stats:", model["stats"], flush=True)
    print("clean p_kgw=%.4f  p_uni(bins)=%s" % (model["clean"]["p_kgw"],
          np.round(model["clean"]["p_uni"], 3)), flush=True)
    for f in FAMS:
        print(f"  {f}: {model['fam'][f]}", flush=True)

    # in-sample sanity (not for selection)
    s = np.concatenate([forward_backward(d, model) for d in docs])
    yy = np.concatenate([d["y"] for d in docs])
    print(f"in-sample pooled TPR@0.1%={tpr_at_fpr(s, yy):.4f}", flush=True)

    for scale in [0.5, 0.75, 1.0]:
        m, sd = oof_eval(docs, n_repeats=4, llr_scale=scale)
        print(f"OOF scale={scale}: @0.1%={m[0]:.4f}±{sd[0]:.4f}  "
              f"@0.05%={m[1]:.4f}  @0.2%={m[2]:.4f}   [{time.time()-t0:.0f}s]",
              flush=True)
