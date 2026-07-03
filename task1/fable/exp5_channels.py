"""Experiment 5: rescue the dead channels — deep-dive on the unigram green bit.

The unigram green bit (green_uni, null p=0.5, strength=1.0) scores AUC~0.51 =
dead. Some labeled spans show STRONGLY NEGATIVE unigram green-frac z. This
script:
  1) classifies every labeled wm span by which channel is elevated,
     inspects the "nothing elevated" and strongly-negative-z spans (CJK/code?);
  2) sweeps unigram greenlist variants (vocab_size, complement, torch randperm)
     and measures pooled AUC + span-level hit rate + entropy-conditioned AUC;
  3) checks whether the clean-token null is really 0.5;
  4) if a live variant is found, builds windowed-z features for it and tests
     whether it improves the grouped-OOF pooled TPR@0.1%FPR under logistic fusion.

Metric of record: repeated grouped-document OOF pooled TPR@0.1%FPR.
"""
from __future__ import annotations
import sys, os, json, time, hashlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SOL = HERE.parent / "solution"
DATA = HERE.parent / "dataset"
sys.path.insert(0, str(SOL))
sys.path.insert(0, str(SOL / "strategies" / "textseal_gumbel"))
import wm_detect as prf  # noqa: E402
from common import data as cdata  # noqa: E402

from lab import (load_trainval, doc_slices, repeated_oof, tpr_at_fpr, fmt,
                 smooth_doc)
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

np.set_printoptions(suppress=True)
t_start = time.time()

X, y, g, names, doc_ids, doc_lens = load_trainval()
ncol = {n: i for i, n in enumerate(names)}
slices = doc_slices(g)
FPRS = (0.001, 0.0005, 0.002)
print(f"X={X.shape}  docs={len(slices)}  wm={y.mean():.1%}", flush=True)

# ------------------------------------------------------------------ load raw --
rowmap = {}
for split in ("train", "validation"):
    for ln in open(DATA / f"{split}.jsonl"):
        r = json.loads(ln)
        rowmap[r["document_id"]] = r
TIDS = [np.asarray(rowmap[d]["token_ids"], np.int64) for d in doc_ids]
PIECES = [rowmap[d]["token_pieces"] for d in doc_ids]
for (lo, hi), t in zip(slices, TIDS):
    assert hi - lo == len(t)

gum = X[:, ncol["raw_gumbel"]].astype(np.float64)
tsl = X[:, ncol["raw_textseal"]].astype(np.float64)
gk = X[:, ncol["green_kgw"]].astype(np.float64)
gu = X[:, ncol["green_uni"]].astype(np.float64)
H = X[:, ncol["H"]].astype(np.float64)

# per-doc novelty masks for correct PRF nulls
MG = np.zeros(len(y), bool); MT = np.zeros(len(y), bool)
for (lo, hi), t in zip(slices, TIDS):
    MG[lo:hi] = prf.novelty_mask(t, prf.GUMBEL_NGRAM, "v2")
    MT[lo:hi] = prf.novelty_mask(t, prf.TS_NGRAM, "v2")


def zstat(vals, mask, mu, var):
    m = mask & np.isfinite(vals)
    n = int(m.sum())
    if n < 3:
        return 0.0, n
    return (vals[m].mean() - mu) / np.sqrt(var / n), n


# ------------------------------------------------------ enumerate labeled spans
spans = []  # dict per contiguous label==1 run
for di, (lo, hi) in enumerate(slices):
    yy = y[lo:hi]
    d = np.diff(np.r_[0, (yy == 1).astype(int), 0])
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0]
    for s, e in zip(starts, ends):
        a, b = lo + s, lo + e  # global [a,b)
        zg, ng = zstat(gum[a:b], MG[a:b], 1.0, 1.0)
        zt, nt = zstat(tsl[a:b], MT[a:b], 1.0, 0.5)
        onesk = np.ones(b - a, bool)
        zk, _ = zstat(gk[a:b], onesk, 0.25, 0.25 * 0.75)
        zu, _ = zstat(gu[a:b], onesk, 0.5, 0.25)
        spans.append(dict(di=di, a=a, b=b, n=b - a, zg=zg, zt=zt, zk=zk, zu=zu,
                          Hmean=H[a:b].mean()))
print(f"\n{len(spans)} labeled wm spans; median len="
      f"{int(np.median([s['n'] for s in spans]))}", flush=True)


# ------------------------------------------------------- span classification --
def classify(s, thr=3.0):
    cands = {"gumbel": s["zg"], "textseal": s["zt"], "kgw": s["zk"],
             "unigram": s["zu"]}
    best = max(cands, key=lambda k: cands[k])
    if cands[best] < thr:
        return "NONE", best, cands[best]
    return best, best, cands[best]


from collections import Counter
cls = Counter()
for s in spans:
    lab, _, _ = classify(s)
    s["cls"] = lab
    cls[lab] += 1
print("span family (max-z channel, thr z>3):", dict(cls), flush=True)

# unigram-elevated subset
uni_pos = [s for s in spans if s["zu"] > 2 and s["cls"] not in ("gumbel", "textseal", "kgw")]
uni_pos_any = [s for s in spans if s["zu"] > 2]
print(f"spans with unigram z>2: {len(uni_pos_any)} (of {len(spans)}); "
      f"tokens={sum(s['n'] for s in uni_pos_any)}", flush=True)
print(f"  of those, NOT dominated by another channel: {len(uni_pos)}", flush=True)


# --------------------------------------------- text nature helpers (CJK/code) --
def frac_cjk(pieces):
    tot = 0; cjk = 0
    for p in pieces:
        for ch in p:
            if ch in "Ġ Ċ":
                continue
            tot += 1
            o = ord(ch)
            if (0x3000 <= o <= 0x9FFF) or (0x20000 <= o <= 0x2FFFF) or (0xF900 <= o <= 0xFAFF):
                cjk += 1
    return cjk / max(tot, 1)


def looks_codey(pieces):
    txt = "".join(pieces).replace("Ġ", " ").replace("Ċ", "\n")
    punct = sum(txt.count(c) for c in "{}()[];=<>|/\\`_")
    digits = sum(c.isdigit() for c in txt)
    return (punct + digits) / max(len(txt), 1)


def snippet(s, k=22):
    return "".join(PIECES[s["di"]][s["a"] - slices[s["di"]][0]:
                                    s["a"] - slices[s["di"]][0] + k]
                   ).replace("Ġ", " ").replace("Ċ", "\\n")[:140]


print("\n--- 'NONE' spans (no channel z>3): what are they? ---", flush=True)
none_spans = [s for s in spans if s["cls"] == "NONE"]
print(f"{len(none_spans)} NONE spans; "
      f"mean CJK frac={np.mean([frac_cjk(PIECES[s['di']][s['a']-slices[s['di']][0]:s['b']-slices[s['di']][0]]) for s in none_spans]):.3f}",
      flush=True)
for s in sorted(none_spans, key=lambda z: -z["n"])[:8]:
    pc = PIECES[s["di"]][s["a"]-slices[s["di"]][0]:s["b"]-slices[s["di"]][0]]
    print(f"  n={s['n']:4d} zg={s['zg']:+.1f} zt={s['zt']:+.1f} zk={s['zk']:+.1f} "
          f"zu={s['zu']:+.1f} cjk={frac_cjk(pc):.2f} code={looks_codey(pc):.2f} "
          f"| {snippet(s)}", flush=True)

print("\n--- strongly NEGATIVE unigram-z spans (zu < -3) ---", flush=True)
neg = sorted([s for s in spans if s["zu"] < -3], key=lambda z: z["zu"])
print(f"{len(neg)} spans with zu<-3", flush=True)
for s in neg[:12]:
    pc = PIECES[s["di"]][s["a"]-slices[s["di"]][0]:s["b"]-slices[s["di"]][0]]
    print(f"  zu={s['zu']:+.1f} n={s['n']:4d} cls={s['cls']:8s} zg={s['zg']:+.1f} "
          f"zt={s['zt']:+.1f} zk={s['zk']:+.1f} cjk={frac_cjk(pc):.2f} "
          f"code={looks_codey(pc):.2f} | {snippet(s)}", flush=True)
# how correlated is negative-zu with kgw/gumbel/textseal being the real family?
neg_cls = Counter(s["cls"] for s in neg)
print("  family of zu<-3 spans:", dict(neg_cls), flush=True)


# ================================================================ PART 2 =======
print("\n" + "=" * 70, flush=True)
print("PART 2: unigram greenlist variants", flush=True)
print("=" * 70, flush=True)

UNI_KEY = cdata.PARAMS["unigram"]["watermark_key"]
FRAC = cdata.PARAMS["unigram"]["fraction"]


def hfn(x):
    return int.from_bytes(hashlib.sha256(np.int64(x)).digest()[:4], "little")


def np_mask(vocab, frac=FRAC, key=UNI_KEY):
    rng = np.random.default_rng(hfn(key))
    ng = int(frac * vocab)
    m = np.array([True] * ng + [False] * (vocab - ng))
    rng.shuffle(m)
    return m


def torch_randperm_mask(vocab, frac=FRAC, key=UNI_KEY):
    try:
        import torch
    except Exception:
        return None
    ng = int(frac * vocab)
    gseed = torch.Generator()
    gseed.manual_seed(int(key))
    perm = torch.randperm(vocab, generator=gseed).numpy()
    m = np.zeros(vocab, bool); m[perm[:ng]] = True
    return m


ALL_T = np.concatenate(TIDS)
assert len(ALL_T) == len(y)
ywm = (y == 1)
yclean = (y == 0)


def eval_variant(name, mask):
    vmax = mask.shape[0]
    tok = ALL_T.copy()
    inb = tok < vmax
    green = np.zeros(len(tok), np.float64)
    green[inb] = mask[tok[inb]].astype(np.float64)
    auc = roc_auc_score(y, green)
    # entropy-conditioned (unigram only shifts high-entropy tokens)
    hi = H > 1.5
    auc_hi = roc_auc_score(y[hi], green[hi]) if len(np.unique(y[hi])) == 2 else float("nan")
    clean_mean = float(green[yclean].mean())
    # span-level: fraction of wm spans with green-frac z>2. Use the variant's
    # OWN clean baseline as null (mu=clean_mean), NOT 0.5 — otherwise a corpus-
    # wide green-frac offset (from which real tokens happen to land green under
    # this mask) inflates every span's z spuriously. This is the honest metric.
    p0 = clean_mean
    nhit = ntot = 0
    for s in spans:
        gg = green[s["a"]:s["b"]]; n = len(gg)
        z = (gg.mean() - p0) / np.sqrt(p0 * (1 - p0) / n)
        nhit += z > 2; ntot += 1
    # naive metric (mu=0.5) shown too, to expose the confound
    nhit50 = sum((green[s["a"]:s["b"]].mean() - 0.5) /
                 np.sqrt(0.25 / (s["b"] - s["a"])) > 2 for s in spans)
    print(f"  {name:28s} vocab={vmax:6d}  AUC={auc:.4f}  AUC|H>1.5={auc_hi:.4f}  "
          f"spanhit(z>2 vs OWN null)={nhit}/{ntot}={nhit/ntot:.2f}  "
          f"[naive mu=0.5: {nhit50/ntot:.2f}]  clean_p={clean_mean:.4f}", flush=True)
    return dict(name=name, mask=mask, green=green, auc=auc, auc_hi=auc_hi,
                spanhit=nhit / ntot, clean_p=clean_mean)


variants = []
for v in (152064, 151936, 151665, 151643):
    variants.append(eval_variant(f"np vocab={v}", np_mask(v)))
# complement of the shipped 152064 mask (green/red swapped)
variants.append(eval_variant("np vocab=152064 COMPLEMENT", ~np_mask(152064)))
for v in (152064, 151936):
    tm = torch_randperm_mask(v)
    if tm is not None:
        variants.append(eval_variant(f"torch randperm vocab={v}", tm))

print("\n  NOTE: AUC<<0.5 means the RED partition carries the signal (complement).",
      flush=True)

# entropy-conditioned sweep on the SHIPPED mask: does unigram live only at high
# entropy (0.5B H) or high true-generator entropy (7B H7)? report wm-vs-clean
# green frac + AUC in each entropy bucket.
H7 = X[:, ncol["H7"]].astype(np.float64)
_ship = np_mask(152064)
_tok = ALL_T; _inb = _tok < 152064
_g = np.zeros(len(_tok)); _g[_inb] = _ship[_tok[_inb]]
print("\n  entropy-conditioned (shipped vocab=152064):", flush=True)
for tag, Hh in (("H_0.5B", H), ("H7_7B", H7)):
    for thr in (0.0, 1.5, 3.0, 5.0):
        m = Hh > thr
        if len(np.unique(y[m])) < 2 or m.sum() < 500:
            continue
        a = roc_auc_score(y[m], _g[m])
        dw = _g[m & ywm].mean() - _g[m & yclean].mean()
        print(f"    {tag}>{thr:>3}: n={m.sum():6d}  AUC={a:.4f}  "
              f"green(wm-clean)={dw:+.4f}", flush=True)


# ================================================================ PART 3 =======
print("\n" + "=" * 70, flush=True)
print("PART 3: is the clean-side null really 0.5 / 0.25?", flush=True)
print("=" * 70, flush=True)

ship = np_mask(152064)
tok = ALL_T; inb = tok < 152064
green_ship = np.zeros(len(tok)); green_ship[inb] = ship[tok[inb]]
print(f"unigram green frac on CLEAN tokens (label==0): "
      f"{green_ship[yclean].mean():.4f}  (null=0.5)", flush=True)
print(f"unigram green frac on WM   tokens (label==1): "
      f"{green_ship[ywm].mean():.4f}", flush=True)
print(f"kgw green frac on CLEAN tokens: {gk[yclean].mean():.4f}  (null=0.25)",
      flush=True)
print(f"kgw green frac on WM   tokens: {gk[ywm].mean():.4f}", flush=True)
# per-doc clean green frac distribution (is the null text-dependent?)
perdoc = []
for (lo, hi) in slices:
    m = yclean[lo:hi]
    if m.sum() > 20:
        perdoc.append(green_ship[lo:hi][m].mean())
perdoc = np.array(perdoc)
print(f"per-doc CLEAN unigram green frac: mean={perdoc.mean():.4f} "
      f"std={perdoc.std():.4f} min={perdoc.min():.4f} max={perdoc.max():.4f} "
      f"(n_docs={len(perdoc)})", flush=True)
# high-entropy clean tokens only
hc = yclean & (H > 1.5)
print(f"unigram green frac on CLEAN & H>1.5 tokens: {green_ship[hc].mean():.4f}",
      flush=True)


# ================================================================ PART 4 =======
print("\n" + "=" * 70, flush=True)
print("PART 4: fusion — does any unigram variant improve grouped-OOF TPR?", flush=True)
print("=" * 70, flush=True)


def _cum(x):
    return np.concatenate([[0.0], np.cumsum(x)])


def windowed_z(green, mu, var, half, weight=None):
    """centered windowed z of a 0/1 (or weighted) green stream, per-doc."""
    out = np.zeros(len(green))
    for (lo, hi) in slices:
        s = green[lo:hi].astype(np.float64)
        n = len(s)
        if weight is None:
            cs = _cum(s); idx = np.arange(n)
            a = np.maximum(0, idx - half); b = np.minimum(n, idx + half + 1)
            cnt = b - a
            frac = (cs[b] - cs[a]) / cnt
            out[lo:hi] = (frac - mu) / np.sqrt(var / cnt)
        else:
            w = weight[lo:hi].astype(np.float64)
            ww = np.maximum(w, 0.0)
            csx = _cum(ww * s); csw = _cum(ww); csq = _cum(ww * ww)
            idx = np.arange(n)
            a = np.maximum(0, idx - half); b = np.minimum(n, idx + half + 1)
            W1 = csw[b] - csw[a]; W2 = csq[b] - csq[a]; WS = csx[b] - csx[a]
            wmean = np.where(W1 > 0, WS / np.maximum(W1, 1e-12), mu)
            neff = np.where(W2 > 0, (W1 * W1) / np.maximum(W2, 1e-12), 0.0)
            out[lo:hi] = (wmean - mu) * np.sqrt(np.maximum(neff, 0.0) / var)
    return out


# pick the best variant by TRUE token-level discrimination |AUC-0.5| (span-hit
# is confounded by corpus offset, so it is NOT used for selection).
best = max(variants, key=lambda v: abs(v["auc"] - 0.5))
print(f"best variant by |AUC-0.5|: {best['name']} "
      f"(AUC={best['auc']:.4f}, |AUC-0.5|={abs(best['auc']-0.5):.4f}, "
      f"spanhit={best['spanhit']:.2f})", flush=True)
bg = best["green"]
# if complement carries signal, orient so that 'green' is the elevated side
oriented = bg if best["auc"] >= 0.5 else (1.0 - bg)
sqrtH = np.sqrt(np.maximum(H, 0.0))
new_feats = {
    "uniX_w101": windowed_z(oriented, 0.5, 0.25, 50),
    "uniX_w901": windowed_z(oriented, 0.5, 0.25, 450),
    "uniX_wH200": windowed_z(oriented, 0.5, 0.25, 200, weight=sqrtH),
}
NEW = np.stack([new_feats[k] for k in new_feats], 1).astype(np.float64)
for k in new_feats:
    print(f"  built {k}: single-feature pooled TPR@0.1% = "
          f"{tpr_at_fpr(new_feats[k], y):.4f}", flush=True)

Xd = X.astype(np.float64)
base_zmax = tpr_at_fpr(X[:, ncol["zmax_w22"]], y)
print(f"\nBASELINE zmax_w22 pooled = {base_zmax:.4f}", flush=True)


def lr_fp(cols_extra=None, C=0.3):
    def fp(trn, te):
        Xa = Xd if cols_extra is None else np.concatenate([Xd, cols_extra], 1)
        sc = StandardScaler().fit(Xa[trn])
        clf = LogisticRegression(C=C, max_iter=2000)
        clf.fit(sc.transform(Xa[trn]), y[trn])
        return clf.decision_function(sc.transform(Xa[te]))
    return fp


def run(tag, fp, base=None, reps=4):
    t0 = time.time()
    r = repeated_oof(X, y, g, fp, n_repeats=reps, k=6, fprs=FPRS)
    print(f"  {tag:34s} {fmt(r, base)}   [{time.time()-t0:.0f}s]", flush=True)
    return r

r_base = run("LR existing-45", lr_fp(None))
m_base = r_base[0.001][0]
r_new = run("LR existing-45 + uniX(3)", lr_fp(NEW), base=m_base)
# also try replacing only the dead zu_* cols? just report add.

# save best OOF (whichever fusion wins)
best_oof = r_new["oof"] if r_new[0.001][0] >= r_base[0.001][0] else r_base["oof"]
np.save(HERE / "exp5_best_oof.npy", best_oof.astype(np.float32))
print(f"\nsaved best OOF -> {HERE / 'exp5_best_oof.npy'}", flush=True)
print(f"[done {time.time()-t_start:.0f}s]", flush=True)
